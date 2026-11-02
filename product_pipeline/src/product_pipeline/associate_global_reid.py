"""ReID-based global identity association for the two-camera product run.

The geometry associator (`associate_global.associate_global_tracks`) pairs at
most one left and one right local track per identity and cannot rejoin
fragmented tracks, so every fragment becomes a new global id and identity
handoffs surface as mid-game color switches. This stage wires the measured
de-cross + OSNet merge recipe (game4 GT pack: global IDF1 0.561 -> 0.795)
into the product path:

1. split each camera's person tracks at appearance change-points (torso
   feature) so one local id never spans two players;
2. compute a per-track OSNet embedding and greedily merge tracks that agree in
   appearance (and field position for cross-camera links), with the hard
   constraint that same-camera time-overlapping tracks never merge;
3. emit the same association contract as the geometry stage: detections
   annotated with global ids, `global_track_map` rows, aligned timeline.

Cross-camera co-occurrence is judged in *aligned* frame indices (the pack
tools assumed pre-aligned clips; product videos are aligned via
`AlignmentPlan` offsets).
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .associate_global import (
    _annotate_detections_with_global_ids,
    _build_timeline,
    _collect_person_track_counts,
)
from .io_models import AlignmentPlan
from .merge_player_tracklets_reid import (
    TrackRecord,
    _field_xy_by_track,
    _median_field_distance,
    _merge_clusters,
    _merge_featurizer,
    _normalize,
)
from .parallel_cameras import run_cameras
from .split_player_impure_tracklets import (
    _collect_features,
    _make_featurizer,
    _track_boxes,
    split_tracklets,
)

DEFAULT_SPLIT_CHANGE_THRESHOLDS: Dict[str, float] = {
    "torso": 0.35,
    "cnn": 0.35,
    "osnet": 0.20,
}

DEFAULT_IDENTITY_CONFIG: Dict[str, Any] = {
    # RF-DETR occasionally emits a short, contained second box on one player.
    # ByteTrack then gives that duplicate its own short-lived id. Remove only
    # fragments that overlap a much longer track for most of their lifetime;
    # ordinary player crossings have two sustained tracks and are preserved.
    "duplicate_suppression_enabled": True,
    "duplicate_suppression_max_track_frames": 30,
    "duplicate_suppression_min_long_short_ratio": 4.0,
    "duplicate_suppression_min_cooccurrence_frames": 3,
    "duplicate_suppression_min_overlap_ratio": 0.5,
    "duplicate_suppression_bbox_ioa_min": 0.45,
    "duplicate_suppression_field_distance_max_m": 0.75,
    "duplicate_suppression_min_close_ratio": 0.4,
    # A ByteTrack handoff can briefly emit the same player under both the
    # outgoing and incoming ids. Trim only the outgoing tail when the incoming
    # id starts with repeated box/field agreement, the outgoing id dies almost
    # immediately, and the incoming id then persists. This converts a proven
    # handoff into two non-overlapping fragments without relaxing the general
    # same-camera overlap constraint used by the merger.
    "handoff_overlap_trim_enabled": True,
    "handoff_overlap_trim_max_old_tail_frames": 15,
    "handoff_overlap_trim_min_old_history_frames": 15,
    "handoff_overlap_trim_min_new_continuation_frames": 15,
    "handoff_overlap_trim_min_start_close_frames": 2,
    "handoff_overlap_trim_bbox_ioa_min": 0.50,
    "handoff_overlap_trim_field_distance_max_m": 1.50,
    "split_enabled": True,
    # OSNet at 0.20 plus guarded handoff refinement passed the global identity
    # gate on both labeled Game4 and candidate-blind high-confidence QF2 GT.
    # Geometry remains run_game's overall identity-mode default; these are the
    # defaults only after a caller explicitly selects --identity-mode reid.
    "split_feature": "osnet",
    "split_change_threshold": 0.20,
    "split_persistence": 2,
    "split_window": 8,
    "merge_feature": "osnet",
    "cnn_backbone": "mobilenet_v3_small",
    "num_threads": 4,
    "stride": 3,
    "min_valid_fraction": 0.10,
    "min_track_frames": 5,
    "appearance_distance_max": 0.5,
    "field_distance_max_m": 2.5,
    "appearance_weight": 0.6,
    "min_cooccurrence_frames": 3,
    "temporal_merge_max_speed_mps": 9.0,
    "temporal_merge_slack_m": 2.0,
    # Same-camera merges across gaps longer than this are refused: with same-kit
    # players OSNet cannot tell them apart, and a long absence gives the physics
    # gate no leverage, so long-gap merges stitch different players into one
    # identity (spurious presence holes). A player returning after a long gap
    # becomes a new identity instead of a guess.
    "temporal_merge_max_gap_s": 12.0,
    "fps": 30.0,
    # Goal-zone-aware cross-camera linking: goal mouths sit at the edges of
    # both cameras' coverage where projected positions disagree the most, so
    # the standard field gate refuses exactly the keeper links that matter.
    "goal_zone_depth_m": 6.0,
    "goal_zone_link_min_dwell_ratio": 0.5,
    "goal_zone_link_field_distance_max_m": 9.0,
    # Goal-zone links only between records at most this many seconds apart; None (default): any
    # gap. On the QF-1 whole-match labels a 300-s window lowered identity accuracy 0.52 -> 0.43
    # (12-60 s: 0.44), so it stays off; the harmful links are only those across half-time, which
    # period_breaks_s cuts. Its links grow with the square of the match length: worth setting for
    # long sessions where people stand in the goal areas (synthetic 60-min practice: identity
    # 11.7 -> 6.3 min, peak memory 10.5 -> 9.7 GB).
    "goal_zone_link_max_gap_s": None,
    # Greedy pair unions are transitive. Recheck every co-observed cross-camera
    # member pair before accepting a cluster union so a valid A-B edge cannot
    # pull a simultaneous, physically distant C track into the same identity.
    # The tail gate catches sustained identity swaps whose overall median still
    # looks safe. Goal-zone records use the separately configured relaxed gate.
    "cluster_cross_camera_distance_max_m": 2.5,
    "cluster_cross_camera_min_cooccurrence_frames": 3,
    "cluster_cross_camera_tail_bad_fraction_min": 0.05,
    "cluster_cross_camera_tail_min_consecutive_bad_frames": 15,
    "geometry_link_min_cooccurrence_frames": 50,
    "geometry_link_field_distance_max_m": 1.0,
    "geometry_link_appearance_veto_distance": 0.75,
    # Permit multiple almost-equivalent cross-camera fragment links. The cluster
    # overlap constraint still prevents simultaneous same-camera players merging.
    "geometry_link_near_best_margin_m": 0.15,
    # ByteTrack handoffs can duplicate the outgoing/incoming id for one frame.
    "same_camera_overlap_tolerance_frames": 1,
    # Seconds from the match start where play stops and the teams change ends (half-time). No
    # identity link crosses one: after the change the same goal area holds the other team's
    # keeper and defenders, and goal-zone links joined different players' halves (QF-1 labels,
    # 2026-10-30). Each period's identities are then paired one-to-one with the next period's by
    # appearance, most similar first, if their distance is at most appearance_distance_max.
    # Empty (default): one period, no change. "auto": find the end change from the footage
    # (_detect_end_change: goal-area appearance swaps sides) and cut there if found.
    "period_breaks_s": (),
    "period_break_span_s": 240.0,
    "period_break_min_swap_score": 0.0,
    # Identities with fewer detections than this (600 = 20 s at 30 fps) are not paired across a
    # break: too little appearance evidence, and a wrong pair costs more than a missed one.
    "period_relink_min_detections": 600,
    # Player tags (identity seeds: a few boxes per player, spread over the match) name the
    # identities, _apply_identity_seeds. A player's appearance is the mean of their tagged tracks.
    # A cluster whose detections are at least seed_cluster_share_min one player's (tracks within
    # seed_record_distance_max) is named that player, member by member: kept when within
    # seed_member_distance_max of them, moved to another player who is seed_override_margin closer
    # and within seed_record_distance_max. Tracks of other clusters are named only when within
    # seed_record_distance_max. QF-1 labels, 5 tags per player: 0.68 -> 0.84, black/white kit 0.81.
    "seed_record_distance_max": 0.2,
    "seed_cluster_share_min": 0.8,
    "seed_member_distance_max": 0.35,
    "seed_override_margin": 0.06,
    # When only part of the roster tags, a cluster holding no tag can be a player who did not tag,
    # and a look-alike who did pulled their tracks in (QF-1, 9 of 18 tagging: the others 0.75 ->
    # 0.72 and 0.64 -> 0.58). A fragment of a tagged player is never on camera with them; another
    # player is, about as often as chance. So a tagless cluster seen with a player at least this
    # share of chance is someone else: not named that player whole, and a member only when closer
    # to the player than to the rest of its cluster. Halfway between never together (0) and
    # chance (1). On QF-1 the other players' clusters were together 0.5-1.8 of chance with the
    # look-alike, the fragments that lost to their own cluster 0-0.17; 0.25 to 0.75 gave the
    # same result.
    "seed_together_min": 0.5,
    # A tag names the person track whose box overlaps it at least this much (IoU) in its frame.
    "seed_tag_iou_min": 0.3,
}

IDENTITY_SEEDS_SCHEMA = "identity_seeds/1"


# Settings where an explicit null is a value, not "unset": a null goal-zone window means any gap.
NULLABLE_IDENTITY_KEYS = frozenset({"goal_zone_link_max_gap_s"})


def merge_identity_config(config: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(DEFAULT_IDENTITY_CONFIG)
    overrides = config or {}
    for key, value in overrides.items():
        if value is not None or key in NULLABLE_IDENTITY_KEYS:
            merged[key] = value
    if overrides.get("split_feature") is not None and overrides.get("split_change_threshold") is None:
        feature = str(merged["split_feature"])
        if feature in DEFAULT_SPLIT_CHANGE_THRESHOLDS:
            merged["split_change_threshold"] = DEFAULT_SPLIT_CHANGE_THRESHOLDS[feature]
    return merged


def _bbox_intersection_over_smaller(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(value) for value in box_a)
    bx1, by1, bx2, by2 = (float(value) for value in box_b)
    intersection_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_w * intersection_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(area_a, area_b)
    return float(intersection / smaller) if smaller > 0.0 else 0.0


def _suppress_duplicate_person_track_fragments(
    payload: Dict[str, Any],
    *,
    max_track_frames: int,
    min_long_short_ratio: float,
    min_cooccurrence_frames: int,
    min_overlap_ratio: float,
    bbox_ioa_min: float,
    field_distance_max_m: float,
    min_close_ratio: float,
) -> Dict[str, Any]:
    """Remove short duplicate-box tracks while preserving real crossings.

    A fragment is suppressible only when it is much shorter than a second
    track, coexists with that track for most of its lifetime, and repeatedly
    describes a contained box at the same projected field position. This is a
    detector/tracker duplicate signature, unlike an identity handoff (little
    temporal overlap) or a crossing (two sustained tracks).
    """
    track_counts: Dict[int, int] = defaultdict(int)
    pair_samples: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)

    for frame in payload.get("frames", []):
        people: List[Dict[str, Any]] = []
        for track in frame.get("tracks", []):
            if str(track.get("class_name", "")).lower() != "person":
                continue
            local_id = int(track.get("local_track_id", -1))
            if local_id < 0:
                continue
            track_counts[local_id] += 1
            if track.get("bbox_xyxy") and track.get("field_xy_m"):
                people.append(track)

        for i, first in enumerate(people):
            for second in people[i + 1 :]:
                first_id = int(first["local_track_id"])
                second_id = int(second["local_track_id"])
                if first_id == second_id:
                    continue
                pair = tuple(sorted((first_id, second_id)))
                ioa = _bbox_intersection_over_smaller(first["bbox_xyxy"], second["bbox_xyxy"])
                field_distance = float(
                    np.linalg.norm(
                        np.asarray(first["field_xy_m"], dtype=np.float32)
                        - np.asarray(second["field_xy_m"], dtype=np.float32)
                    )
                )
                pair_samples[pair].append((ioa, field_distance))

    suppressed: set[int] = set()
    evidence: List[Dict[str, Any]] = []
    for (first_id, second_id), samples in sorted(pair_samples.items()):
        first_count = int(track_counts[first_id])
        second_count = int(track_counts[second_id])
        short_id, short_count, long_id, long_count = (
            (first_id, first_count, second_id, second_count)
            if first_count <= second_count
            else (second_id, second_count, first_id, first_count)
        )
        cooccurrence = len(samples)
        if short_id in suppressed or long_id in suppressed:
            continue
        if short_count > int(max_track_frames):
            continue
        if long_count < float(min_long_short_ratio) * max(short_count, 1):
            continue
        if cooccurrence < int(min_cooccurrence_frames):
            continue
        if cooccurrence / max(short_count, 1) < float(min_overlap_ratio):
            continue
        close_frames = sum(
            1
            for ioa, field_distance in samples
            if ioa >= float(bbox_ioa_min) and field_distance <= float(field_distance_max_m)
        )
        if close_frames / cooccurrence < float(min_close_ratio):
            continue
        suppressed.add(int(short_id))
        evidence.append(
            {
                "suppressed_local_track_id": int(short_id),
                "kept_local_track_id": int(long_id),
                "suppressed_frames": int(short_count),
                "kept_frames": int(long_count),
                "cooccurrence_frames": int(cooccurrence),
                "close_overlap_frames": int(close_frames),
            }
        )

    removed_detections = 0
    if suppressed:
        for frame in payload.get("frames", []):
            retained = []
            for track in frame.get("tracks", []):
                is_suppressed = (
                    str(track.get("class_name", "")).lower() == "person"
                    and int(track.get("local_track_id", -1)) in suppressed
                )
                if is_suppressed:
                    removed_detections += 1
                else:
                    retained.append(track)
            frame["tracks"] = retained

    return {
        "suppressed_track_count": int(len(suppressed)),
        "suppressed_detection_count": int(removed_detections),
        "pairs": evidence,
    }


def _empty_handoff_overlap_trim_report() -> Dict[str, Any]:
    return {
        "trimmed_handoff_count": 0,
        "trimmed_detection_count": 0,
        "reassigned_detection_count": 0,
        "split_tail_track_count": 0,
        "ambiguous_candidate_count": 0,
        "pairs": [],
    }


def _trim_overlap_handoffs(
    payload: Dict[str, Any],
    *,
    max_old_tail_frames: int,
    min_old_history_frames: int,
    min_new_continuation_frames: int,
    min_start_close_frames: int,
    bbox_ioa_min: float,
    field_distance_max_m: float,
) -> Dict[str, Any]:
    """Trim proven duplicate rows and split any divergent outgoing tail.

    The test is intentionally directional. The incoming track must begin while
    the outgoing track is still present, agree in both image and field space on
    every one of its first ``min_start_close_frames`` frames, and continue well
    after the outgoing track dies. Only the contiguous outgoing prefix that
    retains that box/field agreement is removed. A divergence and every later
    outgoing row are preserved under a fresh local id, keeping the incoming and
    player mutually exclusive in the same-camera merger. A genuine crossing
    where both tracks keep running therefore remains untouched. Ambiguous
    one-to-many candidates are also left intact rather than guessed.
    """
    integer_settings = {
        "max_old_tail_frames": int(max_old_tail_frames),
        "min_old_history_frames": int(min_old_history_frames),
        "min_new_continuation_frames": int(min_new_continuation_frames),
        "min_start_close_frames": int(min_start_close_frames),
    }
    for setting_name, value in integer_settings.items():
        if value < 1:
            raise ValueError(f"{setting_name} must be at least 1")
    if int(max_old_tail_frames) < int(min_start_close_frames):
        raise ValueError("max_old_tail_frames must be at least min_start_close_frames")
    if not np.isfinite(float(bbox_ioa_min)) or not (0.0 < float(bbox_ioa_min) <= 1.0):
        raise ValueError("bbox_ioa_min must be in (0, 1]")
    if not np.isfinite(float(field_distance_max_m)) or float(field_distance_max_m) <= 0.0:
        raise ValueError("field_distance_max_m must be finite and greater than 0")

    rows_by_track: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for frame in payload.get("frames", []):
        frame_index = int(frame.get("frame_index", -1))
        for track in frame.get("tracks", []):
            if str(track.get("class_name", "")).lower() != "person":
                continue
            local_id = int(track.get("local_track_id", -1))
            if local_id >= 0:
                rows_by_track[local_id][frame_index] = track

    def _close_evidence(
        old_track: Optional[Dict[str, Any]],
        new_track: Optional[Dict[str, Any]],
    ) -> Optional[Tuple[float, float]]:
        if old_track is None or new_track is None:
            return None
        old_bbox = old_track.get("bbox_xyxy")
        new_bbox = new_track.get("bbox_xyxy")
        old_field = old_track.get("field_xy_m")
        new_field = new_track.get("field_xy_m")
        if not old_bbox or not new_bbox or not old_field or not new_field:
            return None
        ioa = _bbox_intersection_over_smaller(old_bbox, new_bbox)
        field_distance = float(
            np.linalg.norm(np.asarray(old_field, dtype=np.float32) - np.asarray(new_field, dtype=np.float32))
        )
        if ioa < float(bbox_ioa_min) or field_distance > float(field_distance_max_m):
            return None
        return float(ioa), float(field_distance)

    candidate_rows: List[Dict[str, Any]] = []
    close_frame_count = max(int(min_start_close_frames), 1)
    frames_by_track = {track_id: sorted(rows) for track_id, rows in rows_by_track.items() if rows}
    # An outgoing track qualifies only if it ends close_frame_count..max_old_tail_frames frames
    # into the incoming one: look those up by end frame instead of trying every track.
    ends = sorted((frames[-1], track_id) for track_id, frames in frames_by_track.items())
    end_frames = [end for end, _track_id in ends]
    for new_id, new_rows in sorted(rows_by_track.items()):
        new_frames = frames_by_track.get(new_id)
        if not new_frames:
            continue
        new_start = int(new_frames[0])
        low = bisect.bisect_left(end_frames, new_start + close_frame_count - 1)
        high = bisect.bisect_right(end_frames, new_start + int(max_old_tail_frames) - 1)
        for old_id in sorted(track_id for _end, track_id in ends[low:high]):
            if old_id == new_id:
                continue
            old_rows = rows_by_track[old_id]
            old_frames = frames_by_track[old_id]
            if int(old_frames[0]) >= new_start:
                continue
            old_end = int(old_frames[-1])
            old_tail_span = old_end - new_start + 1

            old_history_frames = bisect.bisect_left(old_frames, new_start)
            if old_history_frames < int(min_old_history_frames):
                continue
            new_continuation_frames = len(new_frames) - bisect.bisect_right(new_frames, old_end)
            if new_continuation_frames < int(min_new_continuation_frames):
                continue

            start_ioas: List[float] = []
            start_field_distances: List[float] = []
            for frame_index in range(new_start, new_start + close_frame_count):
                evidence = _close_evidence(
                    old_rows.get(frame_index),
                    new_rows.get(frame_index),
                )
                if evidence is None:
                    break
                ioa, field_distance = evidence
                start_ioas.append(ioa)
                start_field_distances.append(field_distance)

            if len(start_ioas) != close_frame_count:
                continue
            candidate_rows.append(
                {
                    "old_local_track_id": int(old_id),
                    "new_local_track_id": int(new_id),
                    "new_start_frame": int(new_start),
                    "old_end_frame": int(old_end),
                    "old_tail_span_frames": int(old_tail_span),
                    "old_history_frames": int(old_history_frames),
                    "new_continuation_frames": int(new_continuation_frames),
                    "start_close_frames": int(close_frame_count),
                    "min_start_bbox_ioa": float(min(start_ioas)),
                    "max_start_field_distance_m": float(max(start_field_distances)),
                }
            )

    candidates_by_old: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    candidates_by_new: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        candidates_by_old[int(row["old_local_track_id"])].append(row)
        candidates_by_new[int(row["new_local_track_id"])].append(row)

    accepted = [
        row
        for row in candidate_rows
        if len(candidates_by_old[int(row["old_local_track_id"])]) == 1
        and len(candidates_by_new[int(row["new_local_track_id"])]) == 1
    ]
    accepted_pairs = {(int(row["old_local_track_id"]), int(row["new_local_track_id"])) for row in accepted}
    ambiguous_candidate_count = sum(
        1
        for row in candidate_rows
        if (int(row["old_local_track_id"]), int(row["new_local_track_id"])) not in accepted_pairs
    )

    next_local_id = max(rows_by_track, default=-1) + 1
    duplicate_frames_by_old: Dict[int, set[int]] = {}
    divergent_frames_by_old: Dict[int, set[int]] = {}
    split_tail_id_by_old: Dict[int, int] = {}
    for row in accepted:
        old_id = int(row["old_local_track_id"])
        new_id = int(row["new_local_track_id"])
        new_start = int(row["new_start_frame"])
        old_rows = rows_by_track[old_id]
        new_rows = rows_by_track[new_id]
        duplicate_frames: set[int] = set()
        divergent_frames: set[int] = set()
        has_diverged = False
        for frame_index in sorted(frame for frame in old_rows if frame >= new_start):
            is_close = _close_evidence(old_rows.get(frame_index), new_rows.get(frame_index)) is not None
            if is_close and not has_diverged:
                duplicate_frames.add(int(frame_index))
            else:
                has_diverged = True
                divergent_frames.add(int(frame_index))
        duplicate_frames_by_old[old_id] = duplicate_frames
        divergent_frames_by_old[old_id] = divergent_frames
        if divergent_frames:
            split_tail_id_by_old[old_id] = int(next_local_id)
            next_local_id += 1

    removed_by_old: Dict[int, int] = defaultdict(int)
    reassigned_by_old: Dict[int, int] = defaultdict(int)
    if duplicate_frames_by_old:
        for frame in payload.get("frames", []):
            frame_index = int(frame.get("frame_index", -1))
            retained: List[Dict[str, Any]] = []
            for track in frame.get("tracks", []):
                local_id = int(track.get("local_track_id", -1))
                is_person = str(track.get("class_name", "")).lower() == "person"
                if is_person and frame_index in duplicate_frames_by_old.get(local_id, set()):
                    removed_by_old[local_id] += 1
                    continue
                if is_person and frame_index in divergent_frames_by_old.get(local_id, set()):
                    track["local_track_id"] = int(split_tail_id_by_old[local_id])
                    reassigned_by_old[local_id] += 1
                retained.append(track)
            frame["tracks"] = retained

    for row in accepted:
        old_id = int(row["old_local_track_id"])
        row["trimmed_detection_count"] = int(removed_by_old[old_id])
        row["reassigned_detection_count"] = int(reassigned_by_old[old_id])
        row["split_tail_local_track_id"] = split_tail_id_by_old.get(old_id)
    return {
        "trimmed_handoff_count": int(len(accepted)),
        "trimmed_detection_count": int(sum(removed_by_old.values())),
        "reassigned_detection_count": int(sum(reassigned_by_old.values())),
        "split_tail_track_count": int(len(split_tail_id_by_old)),
        "ambiguous_candidate_count": int(ambiguous_candidate_count),
        "pairs": accepted,
    }


def _records_from_payload(
    payload: Dict[str, Any],
    *,
    camera: str,
    start_frame: int,
    features: Dict[int, List[Tuple[int, np.ndarray]]],
    min_track_frames: int,
    to_aligned: Optional[Callable[[int], int]] = None,
) -> Tuple[List[TrackRecord], List[int]]:
    """Build merge records with frame indices shifted into aligned space.

    Returns (records, leftover_local_ids) where leftovers are person tracks too
    short to carry a reliable embedding; they still need singleton global ids.
    """

    def aligned_of(frame_index: int) -> int:
        return to_aligned(frame_index) if to_aligned is not None else frame_index - int(start_frame)

    track_boxes = _track_boxes(payload)
    field_xy = _field_xy_by_track(payload)
    records: List[TrackRecord] = []
    leftovers: List[int] = []
    for local_id, rows in sorted(track_boxes.items()):
        if len(rows) < int(min_track_frames):
            leftovers.append(int(local_id))
            continue
        aligned_frames = {aligned_of(int(fi)) for fi, _bbox in rows}
        samples = features.get(local_id, [])
        embedding: Optional[np.ndarray] = None
        if samples:
            embedding = _normalize(np.mean(np.stack([vec for _fi, vec in samples], axis=0), axis=0))
        records.append(
            TrackRecord(
                key=(camera, int(local_id)),
                clip_id=camera,
                camera=camera,
                frames=aligned_frames,
                start_frame=min(aligned_frames),
                end_frame=max(aligned_frames),
                embedding=embedding,
                field_xy_by_frame={aligned_of(int(fi)): xy for fi, xy in field_xy.get(local_id, {}).items()},
                detection_count=len(rows),
            )
        )
    return records, leftovers


def _remap_features_after_split(
    payload: Dict[str, Any],
    source_features: Dict[int, List[Tuple[int, np.ndarray]]],
) -> Dict[int, List[Tuple[int, np.ndarray]]]:
    """Move pre-split samples onto the new local ids without rereading the video."""
    split_id_by_source_frame: Dict[Tuple[int, int], int] = {}
    for frame in payload.get("frames", []):
        frame_index = int(frame.get("frame_index", -1))
        for track in frame.get("tracks", []):
            if str(track.get("class_name", "")).lower() != "person":
                continue
            source_id = track.get("source_local_track_id")
            split_id = track.get("local_track_id")
            if source_id is None or split_id is None:
                continue
            split_id_by_source_frame[(int(source_id), frame_index)] = int(split_id)

    remapped: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
    for source_id, samples in source_features.items():
        for frame_index, feature in samples:
            split_id = split_id_by_source_frame.get((int(source_id), int(frame_index)))
            if split_id is not None:
                remapped[split_id].append((int(frame_index), feature))
    return dict(remapped)


def _boundary_position(record: TrackRecord, *, first: bool) -> Optional[Tuple[int, float, float]]:
    if not record.field_xy_by_frame:
        return None
    frame = min(record.field_xy_by_frame) if first else max(record.field_xy_by_frame)
    x, y = record.field_xy_by_frame[frame]
    return int(frame), float(x), float(y)


def _filter_physically_feasible_pairs(
    pairs: List[Tuple[float, int, int]],
    records: List[TrackRecord],
    *,
    max_speed_mps: float,
    slack_m: float,
    fps: float,
    max_gap_s: float | None = None,
) -> Tuple[List[Tuple[float, int, int]], int]:
    """Drop same-camera temporal merges a real player could not have made.

    Two same-kit players who never co-appear on one camera look identical to
    OSNet; the only counter-evidence is motion. If track B starts far from
    where track A ended relative to the elapsed time, merging them would make
    the identity teleport — reject the pair.
    """
    kept: List[Tuple[float, int, int]] = []
    rejected = 0
    for cost, i, j in pairs:
        a, b = records[i], records[j]
        if a.camera == b.camera:
            earlier, later = (a, b) if a.end_frame <= b.start_frame else (b, a)
            end = _boundary_position(earlier, first=False)
            start = _boundary_position(later, first=True)
            if end is not None and start is not None and start[0] > end[0]:
                dt_s = (start[0] - end[0]) / max(float(fps), 1e-6)
                if max_gap_s is not None and dt_s > float(max_gap_s):
                    rejected += 1
                    continue
                distance = float(np.hypot(start[1] - end[1], start[2] - end[2]))
                if distance > float(max_speed_mps) * dt_s + float(slack_m):
                    rejected += 1
                    continue
        kept.append((cost, i, j))
    return kept, rejected


# Pairs within this appearance distance of the threshold are re-decided with the exact per-pair
# distance when counting far-apart pairs (the matrix product rounds differently; its error is far
# below this).
_APPEARANCE_BAND = 1e-3


def _feasible_candidate_pairs(
    records: List[TrackRecord],
    *,
    appearance_distance_max: float,
    field_distance_max_m: float,
    appearance_weight: float,
    min_cooccurrence_frames: int,
    max_speed_mps: float,
    slack_m: float,
    fps: float,
    max_gap_s: float | None,
) -> Tuple[List[Tuple[float, int, int]], int]:
    """`_filter_physically_feasible_pairs(_candidate_pairs(records, ...), records, ...)`, without
    comparing every pair of records one by one: the same kept pairs, in the same order, and the
    same rejected count.

    The physics filter rejects every same-camera pair further apart in time than `max_gap_s`, so
    for those only the number that pass the appearance gate is needed. It is counted with one
    matrix product of the embeddings per camera, and pairs within `_APPEARANCE_BAND` of the
    threshold are re-decided with the exact per-pair distance. Every other same-camera pair goes
    through the original per-pair checks. Cross-camera pairs must share field frames, so only
    records whose field-frame spans overlap are compared.
    """
    fps_eff = max(float(fps), 1e-6)
    app_max = float(appearance_distance_max)
    # Same-camera pairs starting more than this many frames after the earlier record ends are
    # certainly beyond max_gap_s (boundary positions lie inside the records); a frame of margin
    # keeps float rounding out of it. Without a gap limit every pair is checked one by one.
    window = (
        int(np.ceil(float(max_gap_s) * fps_eff)) + 2
        if max_gap_s is not None
        else max((record.end_frame for record in records), default=0) + 1
    )
    embeddings = [record.embedding for record in records]
    norms = [np.linalg.norm(e) if e is not None and e.size else None for e in embeddings]
    first_pos = [_boundary_position(record, first=True) for record in records]
    last_pos = [_boundary_position(record, first=False) for record in records]

    def appearance(i: int, j: int) -> float:
        # _feature_distance with each record's norm computed once: the same value, bit for bit.
        a, b = embeddings[i], embeddings[j]
        if a.size == 0 or b.size == 0 or a.shape != b.shape:
            return 1.0
        an, bn = norms[i], norms[j]
        if an <= 1e-8 or bn <= 1e-8:
            return 1.0
        cosine = float(np.dot(a, b) / (an * bn))
        return float(max(0.0, min(2.0, 1.0 - cosine)))

    kept: List[Tuple[float, int, int]] = []
    rejected = 0

    def same_camera(i: int, j: int) -> None:
        nonlocal rejected
        a, b = records[i], records[j]
        if a.frames & b.frames or a.embedding is None or b.embedding is None:
            return
        cost = appearance(i, j)
        if cost > app_max:
            return
        earlier, later = (i, j) if a.end_frame <= b.start_frame else (j, i)
        end, start = last_pos[earlier], first_pos[later]
        if end is not None and start is not None and start[0] > end[0]:
            dt_s = (start[0] - end[0]) / fps_eff
            if max_gap_s is not None and dt_s > float(max_gap_s):
                rejected += 1
                return
            if float(np.hypot(start[1] - end[1], start[2] - end[2])) > float(max_speed_mps) * dt_s + float(slack_m):
                rejected += 1
                return
        kept.append((float(cost), i, j))

    def cross_camera(i: int, j: int) -> None:
        a, b = records[i], records[j]
        app = appearance(i, j) if a.embedding is not None and b.embedding is not None else None
        field_distance = _median_field_distance(a, b)
        shared = len(set(a.field_xy_by_frame) & set(b.field_xy_by_frame))
        if field_distance is None or shared < int(min_cooccurrence_frames):
            return
        if field_distance > float(field_distance_max_m):
            return
        if app is not None and app > app_max:
            return
        field_term = field_distance / max(float(field_distance_max_m), 1e-6)
        app_term = app if app is not None else 0.5
        cost = float(appearance_weight) * app_term + (1.0 - float(appearance_weight)) * field_term
        kept.append((float(cost), i, j))

    for camera in sorted({record.camera for record in records}):
        members = sorted(
            (index for index, record in enumerate(records) if record.camera == camera),
            key=lambda index: (records[index].start_frame, index),
        )
        starts = np.asarray([records[index].start_frame for index in members], dtype=np.int64)
        exact: set = set()
        far: List[Tuple[int, int]] = []  # (position in members, first later position that is far)
        for position, index in enumerate(members):
            record = records[index]
            if first_pos[index] is None or last_pos[index] is None:
                # No field positions: the physics filter cannot reject its pairs; check them all.
                exact.update((min(index, other), max(index, other)) for other in members if other != index)
                continue
            limit = int(np.searchsorted(starts, record.end_frame + window, side="right"))
            exact.update(
                (min(index, members[other]), max(index, members[other])) for other in range(position + 1, limit)
            )
            far.append((position, limit))
        for i, j in sorted(exact):
            same_camera(i, j)
        rejected += _count_far_same_camera_matches(
            members, far, embeddings, norms, first_pos, last_pos, app_max, appearance, exact
        )

    spans = sorted(
        (min(record.field_xy_by_frame), max(record.field_xy_by_frame), index)
        for index, record in enumerate(records)
        if record.field_xy_by_frame
    )
    cross: set = set()
    for position, (first, last, index) in enumerate(spans):
        for later in range(position + 1, len(spans)):
            other_first, _other_last, other = spans[later]
            if other_first > last:
                break
            if records[other].camera != records[index].camera:
                cross.add((min(index, other), max(index, other)))
    for i, j in sorted(cross):
        cross_camera(i, j)

    kept.sort()
    return kept, rejected


def _count_far_same_camera_matches(
    members: List[int],
    far: List[Tuple[int, int]],
    embeddings: List[Optional[np.ndarray]],
    norms: List[Optional[Any]],
    first_pos: List[Optional[Tuple[int, float, float]]],
    last_pos: List[Optional[Tuple[int, float, float]]],
    app_max: float,
    appearance: Callable[[int, int], float],
    already_checked: set,
) -> int:
    """How many same-camera pairs beyond the time window pass the appearance gate (each one is a
    physics-filter rejection). `far` holds (position, first far position) per record in `members`
    (sorted by start); only partners with field positions and an embedding count."""
    usable = [
        index
        for index in members
        if embeddings[index] is not None
        and embeddings[index].size
        and norms[index] is not None
        and norms[index] > 1e-8
        and first_pos[index] is not None
    ]
    if not far or not usable:
        return 0
    dims = {embeddings[index].shape for index in usable}
    position_of = {index: position for position, index in enumerate(members)}
    if len(dims) != 1:  # mixed widths: _feature_distance gives 1.0 across widths; decide each pair exactly
        count = 0
        for position, limit in far:
            i = members[position]
            for other in members[limit:]:
                pair = (min(i, other), max(i, other))
                if other in usable and i in usable and pair not in already_checked and appearance(*pair) <= app_max:
                    count += 1
        return count
    table = np.stack([np.asarray(embeddings[index], dtype=np.float64) for index in usable])
    table /= np.asarray([float(norms[index]) for index in usable])[:, None]
    usable_positions = np.asarray([position_of[index] for index in usable], dtype=np.int64)
    row_of = {index: row for row, index in enumerate(usable)}
    count = 0
    block = 1024
    rows = [(row_of[members[position]], limit) for position, limit in far if members[position] in row_of]
    for begin in range(0, len(rows), block):
        chunk = rows[begin : begin + block]
        with np.errstate(all="ignore"):  # some BLAS builds raise spurious flags; non-finite values are re-checked
            distance = 1.0 - table[[row for row, _ in chunk]] @ table.T
        for (row, limit), values in zip(chunk, distance):
            later = usable_positions >= limit
            finite = np.isfinite(values)
            near_threshold = later & (~finite | (np.abs(values - app_max) <= _APPEARANCE_BAND))
            count += int(np.count_nonzero(later & finite & (values < app_max - _APPEARANCE_BAND)))
            i = usable[row]
            for other_row in np.flatnonzero(near_threshold):
                j = usable[int(other_row)]
                if appearance(min(i, j), max(i, j)) <= app_max:
                    count += 1
    return count


def _record_goal_zone(record: TrackRecord, field_length_m: float, depth_m: float, min_dwell: float) -> Optional[str]:
    if not record.field_xy_by_frame:
        return None
    left = sum(1 for x, _y in record.field_xy_by_frame.values() if x < depth_m)
    right = sum(1 for x, _y in record.field_xy_by_frame.values() if x > field_length_m - depth_m)
    total = len(record.field_xy_by_frame)
    if left / total >= min_dwell:
        return "left_goal"
    if right / total >= min_dwell:
        return "right_goal"
    return None


def _goal_zone_link_pairs(
    records: List[TrackRecord],
    field_length_m: float | None,
    *,
    depth_m: float,
    min_dwell: float,
    appearance_distance_max: float,
    relaxed_field_max_m: float,
    min_cooccurrence_frames: int,
    max_gap_s: float | None = None,
    fps: float = 30.0,
) -> List[Tuple[float, int, int]]:
    """Supplemental cross-camera pairs for keepers the standard gate refuses.

    Two records from different cameras that both dwell in the SAME goal zone
    are almost certainly the same keeper; the zone itself is the position
    evidence, so the field gate is relaxed (not removed — a keeper and a
    lurking defender can share a zone, so co-occurring records must still
    roughly agree, and non-co-occurring ones need stronger appearance).

    With ``max_gap_s`` only records at most that many seconds apart are paired. Unbounded, every
    two same-zone records across the whole match are compared, and the pairs grow with the square
    of match length (21.5 million on a synthetic 60-min match).
    """
    if field_length_m is None or field_length_m <= 2 * depth_m:
        return []
    from .stitch_player_tracklets import _feature_distance

    zones = [_record_goal_zone(r, float(field_length_m), depth_m, min_dwell) for r in records]
    if max_gap_s is None:
        candidates: Any = (
            (i, j) for i in range(len(records)) if zones[i] is not None for j in range(i + 1, len(records))
        )
    else:
        # Each pair once, from its earlier-starting record: partners start at most max_gap_s after
        # it ends, which is exactly a time gap of at most max_gap_s.
        window = float(max_gap_s) * max(float(fps), 1e-6)
        zoned = sorted((records[k].start_frame, k) for k in range(len(records)) if zones[k] is not None)
        starts = [start for start, _k in zoned]
        found = set()
        for position, (_start, x) in enumerate(zoned):
            limit = bisect.bisect_right(starts, records[x].end_frame + window)
            found.update((min(x, y), max(x, y)) for _s, y in zoned[position + 1 : limit])
        candidates = sorted(found)
    pairs: List[Tuple[float, int, int]] = []
    for i, j in candidates:
        if zones[j] != zones[i]:
            continue
        a, b = records[i], records[j]
        if a.camera == b.camera:
            continue
        if a.embedding is None or b.embedding is None:
            continue
        app = _feature_distance(a.embedding, b.embedding)
        shared = set(a.field_xy_by_frame) & set(b.field_xy_by_frame)
        if len(shared) >= int(min_cooccurrence_frames):
            distance = _median_field_distance(a, b)
            if distance is None or distance > relaxed_field_max_m:
                continue
            if app > appearance_distance_max:
                continue
        elif app > 0.8 * appearance_distance_max:
            continue
        pairs.append((float(app), i, j))
    return pairs


def _geometry_strong_pairs(
    records: List[TrackRecord],
    *,
    min_cooccurrence_frames: int,
    field_distance_max_m: float,
    appearance_veto_distance: float,
    near_best_margin_m: float = 0.0,
) -> List[Tuple[float, int, int]]:
    """Cross-camera links on overwhelming field evidence alone.

    The old geometry associator linked left/right purely by mutual-best field
    proximity; the OSNet merge additionally demands appearance agreement, but
    the same player seen from two opposite viewpoints often embeds
    differently, leaving one human as two identities ("unlinked twins").
    Recover those links: reciprocal-near-best cross-camera pairs co-located at
    sub-meter median distance for many frames link even when appearance is
    ambivalent. Allowing a small absolute near-best margin lets one long track
    recover sequential fragments in the other camera. Appearance keeps only a
    VETO on strong contradiction, and the same-camera time-overlap constraint
    in clustering still rejects incompatible fragments.
    """
    from .stitch_player_tracklets import _feature_distance

    # Only records whose field-frame spans overlap by min_cooccurrence_frames can share that many
    # frames; visit those partners in the original order (i ascending, then j ascending).
    need = max(int(min_cooccurrence_frames), 1)
    spans = sorted(
        (min(record.field_xy_by_frame), max(record.field_xy_by_frame), index)
        for index, record in enumerate(records)
        if record.field_xy_by_frame
    )
    partners: Dict[int, List[int]] = defaultdict(list)
    for position, (first, last, index) in enumerate(spans):
        for later in range(position + 1, len(spans)):
            other_first, other_last, other = spans[later]
            if other_first > last:
                break
            if records[other].camera == records[index].camera:
                continue
            if min(last, other_last) - max(first, other_first) + 1 >= need:
                partners[index].append(other)
                partners[other].append(index)
    cross: Dict[int, List[Tuple[float, int]]] = {}
    for i in range(len(records)):
        for j in sorted(partners.get(i, ())):
            a, b = records[i], records[j]
            shared = set(a.field_xy_by_frame) & set(b.field_xy_by_frame)
            if len(shared) < int(min_cooccurrence_frames):
                continue
            distance = _median_field_distance(a, b)
            if distance is None or distance > float(field_distance_max_m):
                continue
            cross.setdefault(i, []).append((float(distance), j))

    best_distance = {i: min(candidates)[0] for i, candidates in cross.items()}
    pairs: List[Tuple[float, int, int]] = []
    for i, candidates in cross.items():
        for distance, j in candidates:
            if i >= j:
                continue
            if distance > best_distance[i] + float(near_best_margin_m):
                continue
            if distance > best_distance.get(j, float("inf")) + float(near_best_margin_m):
                continue
            a, b = records[i], records[j]
            if a.embedding is not None and b.embedding is not None:
                if _feature_distance(a.embedding, b.embedding) > float(appearance_veto_distance):
                    continue
            pairs.append((0.05 * distance / max(float(field_distance_max_m), 1e-6), i, j))
    return pairs


def _count_unlinked_twins(
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    alignment: AlignmentPlan,
    *,
    distance_m: float = 1.2,
    min_frames: int = 150,
    min_close_fraction: float = 0.95,
    min_consecutive_frames: int = 30,
) -> int:
    """Cross-camera association health: pairs of DIFFERENT global ids from the
    two cameras that sit at the same field spot for a sustained stretch are
    almost certainly one physical player carrying two identities.

    Count aligned frames once per global-id pair and require both a high-close
    local window and a contiguous close run. A local window catches a real twin
    interval inside longer tracks, while the run requirement avoids flagging
    two real players who only meet repeatedly.
    """

    def _positions(detections: Dict[str, Any], camera: str) -> Dict[int, List[Tuple[int, float, float]]]:
        out: Dict[int, List[Tuple[int, float, float]]] = {}
        for frame in detections.get("frames", []):
            aligned = alignment.aligned_index(camera, int(frame.get("frame_index", -1)))
            entries = []
            for track in frame.get("tracks", []):
                gid = track.get("global_player_id")
                xy = track.get("field_xy_m")
                if track.get("class_name") == "person" and gid is not None and xy:
                    entries.append((int(gid), float(xy[0]), float(xy[1])))
            out[aligned] = entries
        return out

    left_by_frame = _positions(left_detections, "left")
    right_by_frame = _positions(right_detections, "right")
    pair_observations: Dict[Tuple[int, int], List[Tuple[int, bool]]] = defaultdict(list)
    for aligned in set(left_by_frame) & set(right_by_frame):
        frame_pairs: set[Tuple[int, int]] = set()
        frame_close_pairs: set[Tuple[int, int]] = set()
        for lg, lx, ly in left_by_frame[aligned]:
            for rg, rx, ry in right_by_frame[aligned]:
                if lg == rg:
                    continue
                pair = (lg, rg)
                frame_pairs.add(pair)
                if float(np.hypot(lx - rx, ly - ry)) < float(distance_m):
                    frame_close_pairs.add(pair)
        for pair in frame_pairs:
            pair_observations[pair].append((int(aligned), pair in frame_close_pairs))

    twins = 0
    window_frames = max(1, int(min_frames))
    for observations in pair_observations.values():
        observations.sort(key=lambda row: row[0])
        if len(observations) < window_frames:
            continue
        close_flags = [is_close for _frame, is_close in observations]
        window_close_count = sum(close_flags[:window_frames])
        best_close_count = window_close_count
        for index in range(window_frames, len(close_flags)):
            window_close_count += int(close_flags[index])
            window_close_count -= int(close_flags[index - window_frames])
            best_close_count = max(best_close_count, window_close_count)
        if best_close_count / window_frames < float(min_close_fraction):
            continue
        longest_run = 0
        current_run = 0
        previous_frame: Optional[int] = None
        for frame, is_close in observations:
            if not is_close:
                current_run = 0
                previous_frame = None
                continue
            current_run = current_run + 1 if previous_frame == frame - 1 else 1
            longest_run = max(longest_run, current_run)
            previous_frame = frame
        if longest_run >= int(min_consecutive_frames):
            twins += 1
    return twins


def _count_teleport_events(
    clusters: Dict[int, Dict[str, List[TrackRecord]]],
    *,
    distance_m: float = 8.0,
    window_frames: int = 30,
) -> int:
    events = 0
    for by_camera in clusters.values():
        for members in by_camera.values():
            # Never splice raw positions from different cameras here. Their
            # calibration residuals and overlapping frame keys can manufacture
            # jumps depending on dictionary insertion order. Cross-camera
            # continuity is evaluated on the fused product timeline instead.
            positions: Dict[int, Tuple[float, float]] = {}
            for record in members:
                positions.update(record.field_xy_by_frame)
            ordered = sorted(positions.items())
            for (fa, (ax, ay)), (fb, (bx, by)) in zip(ordered, ordered[1:]):
                if 0 < fb - fa <= window_frames and float(np.hypot(bx - ax, by - ay)) > distance_m:
                    events += 1
    return events


def _detect_end_change(
    records: List[TrackRecord],
    field_length_m: float | None,
    *,
    depth_m: float,
    fps: float,
    span_s: float,
    min_score: float,
) -> Dict[str, Any]:
    """Find where the teams changed ends (half-time), if they did.

    Whoever stands in a goal area (the keeper, mostly) looks like the same team for the whole half;
    after an end change each goal area looks like the other goal area did before. For a time t the
    swap score compares the mean appearance in each goal area over `span_s` before and after t:
    cos(left before, right after) + cos(right before, left after) - cos(left before, left after) -
    cos(right before, right after). It sits near -0.2 within a half and turns positive only across
    an end change (QF-1: +0.08 at 11:20; its first 10 minutes alone: at most -0.16). Above
    `min_score`, the cut goes to the middle of the slowest minute within two minutes of the best t,
    when players stand around during the break.
    """
    report: Dict[str, Any] = {"detected": False, "break_s": None, "swap_at_s": None, "swap_score": None}
    usable = [r for r in records if r.embedding is not None and r.embedding.size and r.field_xy_by_frame]
    if field_length_m is None or not usable:
        return report
    fps = max(float(fps), 1e-6)
    seconds = int(max(max(r.field_xy_by_frame) for r in usable) / fps) + 1
    span = int(span_s)
    if seconds < 2 * span + 1:
        return report
    dim = usable[0].embedding.shape[0]
    zone = np.zeros((2, seconds, dim))
    speed_sum = np.zeros(seconds)
    speed_count = np.zeros(seconds)
    for record in usable:
        if record.embedding.shape[0] != dim:
            continue
        frames = np.asarray(sorted(record.field_xy_by_frame), dtype=np.int64)
        xy = np.asarray([record.field_xy_by_frame[int(f)] for f in frames], dtype=np.float64)
        second = np.clip((frames / fps).astype(np.int64), 0, seconds - 1)
        embedding = _normalize(record.embedding)
        for goal, inside in enumerate((xy[:, 0] < depth_m, xy[:, 0] > float(field_length_m) - depth_m)):
            if inside.any():
                where, count = np.unique(second[inside], return_counts=True)
                zone[goal, where] += count[:, None] * embedding[None, :]
        step = 15  # half a second at 30 fps: speed over a step, not frame-to-frame jitter
        if len(frames) > step:
            elapsed = (frames[step:] - frames[:-step]) / fps
            speed = np.hypot(*(xy[step:] - xy[:-step]).T) / np.maximum(elapsed, 1e-6)
            keep = (elapsed <= 2.0) & (speed < 10.0)
            np.add.at(speed_sum, second[step:][keep], speed[keep])
            np.add.at(speed_count, second[step:][keep], 1)

    total = np.concatenate([np.zeros((2, 1, dim)), np.cumsum(zone, axis=1)], axis=1)

    def mean(goal: int, start: int, end: int) -> np.ndarray:  # seconds [start, end)
        return _normalize(total[goal, end] - total[goal, start])

    best_t, best_score = None, -np.inf
    for t in range(span, seconds - span + 1, 10):
        left_before, right_before = mean(0, t - span, t), mean(1, t - span, t)
        left_after, right_after = mean(0, t, t + span), mean(1, t, t + span)
        score = float(
            left_before @ right_after
            + right_before @ left_after
            - left_before @ left_after
            - right_before @ right_after
        )
        if score > best_score:
            best_t, best_score = t, score
    report.update(swap_at_s=best_t, swap_score=round(best_score, 4))
    if best_t is None or best_score <= float(min_score):
        return report
    speed_total = np.concatenate([[0.0], np.cumsum(speed_sum)])
    count_total = np.concatenate([[0.0], np.cumsum(speed_count)])
    slowest = None
    for centre in range(max(best_t - 120, 30), min(best_t + 120, seconds - 30) + 1, 5):
        count = count_total[centre + 30] - count_total[centre - 30]
        if count > 0:
            mean_speed = (speed_total[centre + 30] - speed_total[centre - 30]) / count
            if slowest is None or mean_speed < slowest[0]:
                slowest = (mean_speed, centre)
    report.update(detected=True, break_s=float(slowest[1] if slowest else best_t))
    return report


def load_identity_seeds(payload: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Validate an identity seeds file: {"schema": "identity_seeds/1", "players": [{"player": id,
    "tags": [{"camera": "left"|"right", "frame_index": n, "bbox_xyxy": [x1, y1, x2, y2]}]}]}.
    Returns player -> tags."""
    if not isinstance(payload, dict) or payload.get("schema") != IDENTITY_SEEDS_SCHEMA:
        raise ValueError(f"identity seeds must have schema {IDENTITY_SEEDS_SCHEMA!r}")
    seeds: Dict[str, List[Dict[str, Any]]] = {}
    for row in payload.get("players") or []:
        player = str(row.get("player") or "").strip() if isinstance(row, dict) else ""
        if not player or player in seeds:
            raise ValueError(f"identity seeds need one entry per player id, got {row!r}")
        tags = []
        for tag in row.get("tags") or []:
            box = tag.get("bbox_xyxy") if isinstance(tag, dict) else None
            if (
                not isinstance(tag, dict)
                or tag.get("camera") not in ("left", "right")
                or not isinstance(tag.get("frame_index"), int)
                or tag["frame_index"] < 0
                or not isinstance(box, list)
                or len(box) != 4
                or not all(isinstance(v, (int, float)) for v in box)
                or box[2] <= box[0]
                or box[3] <= box[1]
            ):
                raise ValueError(f"bad identity seed tag for {player}: {tag!r}")
            tags.append({"camera": tag["camera"], "frame_index": int(tag["frame_index"]), "bbox_xyxy": box})
        seeds[player] = tags
    return seeds


def _box_iou(a: List[float], b: List[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _resolve_seed_tags(
    seeds: Dict[str, List[Dict[str, Any]]],
    payloads: Dict[str, Dict[str, Any]],
    record_index: Dict[Tuple[str, int], int],
    *,
    iou_min: float,
) -> Tuple[Dict[str, List[int]], int]:
    """player -> indices of the records their tags fall on, and how many tags found no record (no
    person box overlapping enough, or a track too short to be a merge record)."""
    wanted: Dict[str, set] = defaultdict(set)
    for tags in seeds.values():
        for tag in tags:
            wanted[tag["camera"]].add(tag["frame_index"])
    tracks_at: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for camera, frames in wanted.items():
        for frame in payloads[camera].get("frames", []):
            if isinstance(frame, dict) and frame.get("frame_index") in frames:
                tracks_at[(camera, int(frame["frame_index"]))] = [
                    track
                    for track in frame.get("tracks", [])
                    if isinstance(track, dict)
                    and str(track.get("class_name", "")).lower() == "person"
                    and track.get("bbox_xyxy") is not None
                    and track.get("local_track_id") is not None
                ]
    resolved: Dict[str, List[int]] = defaultdict(list)
    unresolved = 0
    for player, tags in seeds.items():
        for tag in tags:
            best = max(
                (
                    (_box_iou(tag["bbox_xyxy"], track["bbox_xyxy"]), track)
                    for track in tracks_at.get((tag["camera"], tag["frame_index"]), [])
                ),
                key=lambda pair: pair[0],
                default=(0.0, None),
            )
            index = None
            if best[1] is not None and best[0] >= float(iou_min):
                index = record_index.get((tag["camera"], int(best[1]["local_track_id"])))
            if index is None:
                unresolved += 1
            else:
                resolved[player].append(index)
    return dict(resolved), unresolved


def _apply_identity_seeds(
    records: List[TrackRecord],
    labels: List[int],
    seed_records: Dict[str, List[int]],
    *,
    record_distance_max: float,
    cluster_share_min: float,
    member_distance_max: float,
    override_margin: float,
    together_min: float,
    same_camera_overlap_tolerance_frames: int,
) -> Tuple[List[int], Dict[int, str], Dict[str, Any]]:
    """Name identities after tagged players (settings: DEFAULT_IDENTITY_CONFIG seed_*).

    Each player's appearance is the mean of their tagged records. A cluster whose detections are
    mostly one player's (`cluster_share_min` of them on records within `record_distance_max` of
    that player; tagged records count tenfold) is named that player member by member: a member
    within `override_margin` closer to another player (and within `record_distance_max`) is named
    them instead, else it is named the cluster's player if within `member_distance_max`. In other
    clusters a member is named only when within `record_distance_max` of its nearest player.
    A cluster holding no tag that is on camera with a player (their records in clusters holding
    their tag) at least `together_min` times as often as chance would put them together is
    someone else: it is not named that player whole, and a member is named them only if closer to
    them than to the rest of its cluster. Tagged records are always their player. A player is
    never on one camera twice at once: of overlapping records the farther one keeps its cluster.
    Returns the new labels (numbered in record order), label -> player for the named identities,
    and a report.
    """
    tagged: Dict[int, str] = {}
    for player in sorted(seed_records):
        for index in seed_records[player]:
            tagged.setdefault(index, player)  # a record tagged as two players keeps the first
    usable = lambda i: records[i].embedding is not None and records[i].embedding.size  # noqa: E731
    players = sorted(p for p, indices in seed_records.items() if any(usable(i) for i in indices))
    report: Dict[str, Any] = {
        "players": len(players),
        "named_record_count": 0,
        "overlap_unnamed_count": 0,
        "seen_together_unnamed_count": 0,
    }
    if not players:
        return list(labels), {}, report
    prototypes = np.stack(
        [_normalize(sum(_normalize(records[i].embedding) for i in seed_records[p] if usable(i))) for p in players]
    ).astype(np.float64)
    distances: Dict[int, np.ndarray] = {
        i: 1.0 - prototypes @ _normalize(records[i].embedding).astype(np.float64)
        for i in range(len(records))
        if usable(i)
    }

    members: Dict[int, List[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        members[int(label)].append(index)
    tags_in: Dict[int, set] = defaultdict(set)
    for index, player in tagged.items():
        tags_in[int(labels[index])].add(player)
    named: Dict[int, Tuple[str, float]] = {}  # record -> (player, distance to them)

    def cluster_player(indices: List[int]) -> Tuple[Optional[str], bool]:
        votes: Dict[str, float] = defaultdict(float)
        for i in indices:
            if i in tagged:
                votes[tagged[i]] += 10.0 * records[i].detection_count
            elif i in distances and float(distances[i].min()) <= record_distance_max:
                votes[players[int(np.argmin(distances[i]))]] += records[i].detection_count
        total = float(sum(records[i].detection_count for i in indices))
        top = max(votes, key=votes.get) if votes else None
        return top, top is not None and votes[top] >= cluster_share_min * total

    def name_members(
        indices: List[int], top: Optional[str], whole: bool, may_name: Callable[[int, str, float], bool]
    ) -> None:
        for i in indices:
            if i in tagged:
                named[i] = (tagged[i], 0.0)
            elif i not in distances:
                continue
            else:
                nearest = players[int(np.argmin(distances[i]))]
                nearest_distance = float(distances[i].min())
                if whole:
                    top_distance = float(distances[i][players.index(top)])
                    if (
                        nearest != top
                        and nearest_distance <= record_distance_max
                        and (top_distance - nearest_distance >= override_margin)
                    ):
                        named[i] = (nearest, nearest_distance)
                    elif top_distance <= member_distance_max:
                        named[i] = (top, top_distance)
                elif nearest_distance <= record_distance_max and may_name(i, nearest, nearest_distance):
                    named[i] = (nearest, nearest_distance)

    for label, indices in members.items():
        if tags_in[label]:
            name_members(indices, *cluster_player(indices), lambda *_: True)

    # A cluster holding no tag may be a player who did not tag, with a look-alike who did. Where
    # each tagged player is: their records named in clusters holding their tag.
    seen: Dict[Tuple[str, str], set] = defaultdict(set)
    for i, (player, _distance) in named.items():
        if player in tags_in[int(labels[i])]:
            seen[(player, records[i].camera)] |= records[i].frames
    camera_frames: Dict[str, int] = {}
    for record in records:
        camera_frames[record.camera] = max(camera_frames.get(record.camera, 0), record.end_frame + 1)

    def tagless_rule(indices: List[int]) -> Callable[[str], bool]:
        """player -> whether the cluster is on camera with them `together_min` as often as chance."""
        cache: Dict[str, bool] = {}

        def together(player: str) -> bool:
            if player not in cache:
                shared = chance = 0.0
                for i in indices:
                    where = seen[(player, records[i].camera)]
                    shared += len(records[i].frames & where)
                    chance += len(records[i].frames) * len(where) / camera_frames[records[i].camera]
                cache[player] = chance > 0 and shared >= together_min * chance
            return cache[player]

        return together

    for label, indices in members.items():
        if tags_in[label]:
            continue
        together = tagless_rule(indices)
        top, whole = cluster_player(indices)
        whole = whole and not together(top)
        own = [(i, _normalize(records[i].embedding) * float(records[i].detection_count)) for i in indices if usable(i)]
        own_sum = sum(vector for _i, vector in own) if own else None
        own_vector = dict(own)

        def may_name(i: int, player: str, distance: float) -> bool:
            if not together(player):
                return True
            rest = own_sum - own_vector[i]
            norm = float(np.linalg.norm(rest))
            if norm <= 1e-9 or distance < 1.0 - float(_normalize(records[i].embedding) @ (rest / norm)):
                return True
            report["seen_together_unnamed_count"] += 1
            return False

        name_members(indices, top, whole, may_name)

    kept_frames: Dict[Tuple[str, str], set] = defaultdict(set)
    for i in sorted(named, key=lambda i: (named[i][1], i)):  # tagged first, then the closest
        player, _distance = named[i]
        frames = kept_frames[(player, records[i].camera)]
        if len(frames & records[i].frames) > int(same_camera_overlap_tolerance_frames):
            del named[i]
            report["overlap_unnamed_count"] += 1
        else:
            frames |= records[i].frames

    new_labels: List[int] = []
    numbering: Dict[Tuple[str, Any], int] = {}
    player_by_label: Dict[int, str] = {}
    for i, label in enumerate(labels):
        key = ("player", named[i][0]) if i in named else ("cluster", int(label))
        if key not in numbering:
            numbering[key] = len(numbering) + 1
            if key[0] == "player":
                player_by_label[numbering[key]] = str(key[1])
        new_labels.append(numbering[key])
    report["named_record_count"] = len(named)
    return new_labels, player_by_label, report


def _record_periods(records: List[TrackRecord], breaks_s: Any, fps: float) -> List[int]:
    """The period of each record: how many breaks lie before the middle of its aligned frames."""
    breaks = sorted(float(value) * float(fps) for value in (breaks_s or ()))
    return [bisect.bisect_right(breaks, (record.start_frame + record.end_frame) / 2.0) for record in records]


def _relink_periods(
    records: List[TrackRecord],
    labels: List[int],
    periods: List[int],
    *,
    appearance_distance_max: float,
    min_detections: int,
    same_camera_overlap_tolerance_frames: int,
) -> Tuple[List[int], Dict[str, Any]]:
    """Pair each period's identities one-to-one with the next period's by appearance.

    Identities never cross a break when this runs (their links were dropped), so each label lies in
    one period. Pairs are taken most similar first, each identity at most once per side, and only
    within `appearance_distance_max`; a pair whose clusters share more than the tolerance of
    same-camera frames is skipped. Returns the new labels (numbered in record order, like
    `_merge_clusters`) and a report.
    """
    members: Dict[int, List[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        members[int(label)].append(index)
    by_period: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    for label, indices in members.items():
        usable = [i for i in indices if records[i].embedding is not None and records[i].embedding.size]
        weight = sum(records[i].detection_count for i in usable)
        if not usable or sum(records[i].detection_count for i in indices) < int(min_detections) or weight <= 0:
            continue
        mean = sum(_normalize(records[i].embedding) * float(records[i].detection_count) for i in usable)
        by_period[periods[indices[0]]][label] = _normalize(mean)

    def camera_frames(label: int) -> Dict[str, set]:
        frames: Dict[str, set] = defaultdict(set)
        for i in members[label]:
            frames[records[i].camera] |= records[i].frames
        return frames

    parent = {label: label for label in members}

    def find(label: int) -> int:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    linked: List[Dict[str, Any]] = []
    for period in sorted(by_period):
        earlier, later = by_period[period], by_period.get(period + 1, {})
        candidates = sorted(
            (float(max(0.0, 1.0 - float(earlier[a] @ later[b]))), a, b) for a in sorted(earlier) for b in sorted(later)
        )
        used_earlier: set = set()
        used_later: set = set()
        for distance, a, b in candidates:
            if distance > float(appearance_distance_max):
                break
            if a in used_earlier or b in used_later:
                continue
            frames_a, frames_b = camera_frames(a), camera_frames(b)
            if any(
                len(frames_a[camera] & frames_b[camera]) > int(same_camera_overlap_tolerance_frames)
                for camera in frames_b
            ):
                continue
            used_earlier.add(a)
            used_later.add(b)
            parent[find(b)] = find(a)
            linked.append({"period": int(period), "appearance_distance": round(distance, 4)})

    new_labels: List[int] = []
    numbering: Dict[int, int] = {}
    for label in labels:
        root = find(int(label))
        numbering.setdefault(root, len(numbering) + 1)
        new_labels.append(numbering[root])
    report = {
        "paired_identity_count": len(linked),
        "candidate_identities_by_period": {str(p): len(by_period[p]) for p in sorted(by_period)},
        "pairs": linked,
    }
    return new_labels, report


def _cluster_field_positions(
    records: List[TrackRecord],
) -> Dict[int, Tuple[float, float]]:
    """aligned_frame -> field xy for one camera's member records of a cluster."""
    positions: Dict[int, Tuple[float, float]] = {}
    for record in records:
        positions.update(record.field_xy_by_frame)
    return positions


def _build_reid_track_map(
    clusters: Dict[int, Dict[str, List[TrackRecord]]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for gid in sorted(clusters):
        by_camera = clusters[gid]
        left_members = sorted(by_camera.get("left", []), key=lambda r: -r.detection_count)
        right_members = sorted(by_camera.get("right", []), key=lambda r: -r.detection_count)
        left_frames = sum(r.detection_count for r in left_members)
        right_frames = sum(r.detection_count for r in right_members)
        if left_members and right_members:
            support = "both"
            left_positions = _cluster_field_positions(left_members)
            right_positions = _cluster_field_positions(right_members)
            shared = sorted(set(left_positions) & set(right_positions))
            distances = [
                float(
                    np.hypot(
                        left_positions[fi][0] - right_positions[fi][0],
                        left_positions[fi][1] - right_positions[fi][1],
                    )
                )
                for fi in shared
            ]
            match_count = len(shared)
            median_distance = float(np.median(distances)) if distances else None
        elif left_members:
            support = "left"
            match_count, median_distance = 0, None
        else:
            support = "right"
            match_count, median_distance = 0, None
        rows.append(
            {
                "global_player_id": int(gid),
                "left_track_id": int(left_members[0].key[1]) if left_members else None,
                "left_frames": int(left_frames),
                "right_track_id": int(right_members[0].key[1]) if right_members else None,
                "right_frames": int(right_frames),
                "match_count": int(match_count),
                "median_distance_m": median_distance,
                "camera_support": support,
                "left_member_track_ids": "|".join(str(r.key[1]) for r in left_members) or None,
                "right_member_track_ids": "|".join(str(r.key[1]) for r in right_members) or None,
            }
        )
    return rows


def associate_global_tracks_reid(
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    alignment: AlignmentPlan,
    left_video: Path,
    right_video: Path,
    config: Dict[str, Any] | None = None,
    field_length_m: float | None = None,
    featurizer_device: str = "cpu",
    parallel_cameras: bool = False,
    features_from: Dict[str, Any] | None = None,
    seeds: Dict[str, List[Dict[str, Any]]] | None = None,
) -> Dict[str, Any]:
    """Drop-in alternative to `associate_global_tracks` (adds `identity_summary`).

    `featurizer_device` places the OSNet appearance model ("cuda" under the GPU compute profile).
    `parallel_cameras` runs the two cameras' de-cross split at the same time (GPU compute profile);
    each camera's split depends only on its own tracks and video, so the results are the same.
    `features_from` maps a camera to an `identity_features.FeatureStore` computed in match chunks:
    a feature pass it covers samples the same boxes from the store instead of reading the video.
    `seeds` (load_identity_seeds) are player tags that name the identities; the summary's
    `identity_seeds.player_global_ids` maps each named player to their global id.

    Mutates the detections payloads: local track ids are rewritten by the
    de-cross split (originals preserved per-track as `source_local_track_id`)
    and `global_player_id` is annotated on every person track.
    """
    cfg = merge_identity_config(config)

    duplicate_suppression: Dict[str, Any] = {}
    for camera, payload in (("left", left_detections), ("right", right_detections)):
        if bool(cfg["duplicate_suppression_enabled"]):
            duplicate_suppression[camera] = _suppress_duplicate_person_track_fragments(
                payload,
                max_track_frames=int(cfg["duplicate_suppression_max_track_frames"]),
                min_long_short_ratio=float(cfg["duplicate_suppression_min_long_short_ratio"]),
                min_cooccurrence_frames=int(cfg["duplicate_suppression_min_cooccurrence_frames"]),
                min_overlap_ratio=float(cfg["duplicate_suppression_min_overlap_ratio"]),
                bbox_ioa_min=float(cfg["duplicate_suppression_bbox_ioa_min"]),
                field_distance_max_m=float(cfg["duplicate_suppression_field_distance_max_m"]),
                min_close_ratio=float(cfg["duplicate_suppression_min_close_ratio"]),
            )
        else:
            duplicate_suppression[camera] = {
                "suppressed_track_count": 0,
                "suppressed_detection_count": 0,
                "pairs": [],
            }

    split_reports: Dict[str, Any] = {}
    handoff_overlap_trim = {
        "left": _empty_handoff_overlap_trim_report(),
        "right": _empty_handoff_overlap_trim_report(),
    }
    reusable_features: Dict[str, Dict[int, List[Tuple[int, np.ndarray]]]] = {}
    feature_extraction_passes = 0
    stores = features_from or {}
    stored_passes: List[str] = []

    def from_store(camera: str, feature: str) -> bool:
        return camera in stores and stores[camera].feature == feature

    def collect(camera: str, payload: Dict[str, Any], video: Path, feature: str, featurizer: Any) -> Dict[int, Any]:
        if from_store(camera, feature):
            stored_passes.append(camera)
            return stores[camera].collect(
                _track_boxes(payload), stride=int(cfg["stride"]), min_valid_fraction=float(cfg["min_valid_fraction"])
            )
        return _collect_features(
            _track_boxes(payload),
            Path(video),
            stride=int(cfg["stride"]),
            min_valid_fraction=float(cfg["min_valid_fraction"]),
            featurizer=featurizer,
        )

    if bool(cfg["split_enabled"]):
        split_feature = str(cfg["split_feature"])
        split_featurizer = (
            None
            if all(from_store(camera, split_feature) for camera in ("left", "right"))
            else _make_featurizer(
                split_feature,
                cnn_backbone=str(cfg["cnn_backbone"]),
                num_threads=int(cfg["num_threads"]),
                device=featurizer_device,
            )
        )

        def split_camera(camera: str, payload: Dict[str, Any], video: Path) -> Tuple[Any, Any, Dict[str, Any]]:
            split_features = collect(camera, payload, video, split_feature, split_featurizer)
            new_payload, report = split_tracklets(
                payload,
                Path(video),
                featurizer=split_featurizer,
                feature_name=str(cfg["split_feature"]),
                stride=int(cfg["stride"]),
                change_threshold=float(cfg["split_change_threshold"]),
                persistence=int(cfg["split_persistence"]),
                window=int(cfg["split_window"]),
                min_valid_fraction=float(cfg["min_valid_fraction"]),
                features=split_features,
            )
            payload["frames"] = new_payload["frames"]
            # Run on post-split local ids, before reusable features are mapped
            # onto those ids. Removed tail detections therefore cannot leak
            # their old-player appearance samples into the merge embedding.
            trim = None
            if bool(cfg["handoff_overlap_trim_enabled"]):
                trim = _trim_overlap_handoffs(
                    payload,
                    max_old_tail_frames=int(cfg["handoff_overlap_trim_max_old_tail_frames"]),
                    min_old_history_frames=int(cfg["handoff_overlap_trim_min_old_history_frames"]),
                    min_new_continuation_frames=int(cfg["handoff_overlap_trim_min_new_continuation_frames"]),
                    min_start_close_frames=int(cfg["handoff_overlap_trim_min_start_close_frames"]),
                    bbox_ioa_min=float(cfg["handoff_overlap_trim_bbox_ioa_min"]),
                    field_distance_max_m=float(cfg["handoff_overlap_trim_field_distance_max_m"]),
                )
            reusable = None
            if str(cfg["split_feature"]) == str(cfg["merge_feature"]):
                reusable = _remap_features_after_split(payload, split_features)
            counts = {
                key: report[key]
                for key in ("input_local_track_count", "output_local_track_count", "tracks_split_count")
            }
            return trim, reusable, counts

        cameras = (("left", left_detections, left_video), ("right", right_detections, right_video))
        results = run_cameras(
            [partial(split_camera, camera, payload, video) for camera, payload, video in cameras], parallel_cameras
        )
        for (camera, _payload, _video), (trim, reusable, counts) in zip(cameras, results):
            feature_extraction_passes += 1
            if trim is not None:
                handoff_overlap_trim[camera] = trim
            if reusable is not None:
                reusable_features[camera] = reusable
            split_reports[camera] = counts

    merge_feature = str(cfg["merge_feature"])
    merge_featurizer = (
        None
        if all(camera in reusable_features or from_store(camera, merge_feature) for camera in ("left", "right"))
        else _merge_featurizer(
            merge_feature,
            cnn_backbone=str(cfg["cnn_backbone"]),
            num_threads=int(cfg["num_threads"]),
            device=featurizer_device,
        )
    )

    records: List[TrackRecord] = []
    leftovers_by_camera: Dict[str, List[int]] = {}
    for camera, payload, video, start_frame in (
        ("left", left_detections, left_video, alignment.left_start_frame),
        ("right", right_detections, right_video, alignment.right_start_frame),
    ):
        features = reusable_features.get(camera)
        if features is None:
            features = collect(camera, payload, video, merge_feature, merge_featurizer)
            feature_extraction_passes += 1
        camera_records, leftovers = _records_from_payload(
            payload,
            camera=camera,
            start_frame=int(start_frame),
            features=features,
            min_track_frames=int(cfg["min_track_frames"]),
            to_aligned=partial(alignment.aligned_index, camera),
        )
        records.extend(camera_records)
        leftovers_by_camera[camera] = leftovers

    # _filter_physically_feasible_pairs(_candidate_pairs(...)) without comparing every pair one by
    # one: the comparisons grow with the square of the match length.
    pairs, physics_rejected_pairs = _feasible_candidate_pairs(
        records,
        appearance_distance_max=float(cfg["appearance_distance_max"]),
        field_distance_max_m=float(cfg["field_distance_max_m"]),
        appearance_weight=float(cfg["appearance_weight"]),
        min_cooccurrence_frames=int(cfg["min_cooccurrence_frames"]),
        max_speed_mps=float(cfg["temporal_merge_max_speed_mps"]),
        slack_m=float(cfg["temporal_merge_slack_m"]),
        fps=float(cfg["fps"]),
        max_gap_s=float(cfg["temporal_merge_max_gap_s"]),
    )
    goal_zone_pairs = _goal_zone_link_pairs(
        records,
        field_length_m,
        depth_m=float(cfg["goal_zone_depth_m"]),
        min_dwell=float(cfg["goal_zone_link_min_dwell_ratio"]),
        appearance_distance_max=float(cfg["appearance_distance_max"]),
        relaxed_field_max_m=float(cfg["goal_zone_link_field_distance_max_m"]),
        min_cooccurrence_frames=int(cfg["min_cooccurrence_frames"]),
        max_gap_s=None if cfg["goal_zone_link_max_gap_s"] is None else float(cfg["goal_zone_link_max_gap_s"]),
        fps=float(cfg["fps"]),
    )
    geometry_pairs = _geometry_strong_pairs(
        records,
        min_cooccurrence_frames=int(cfg["geometry_link_min_cooccurrence_frames"]),
        field_distance_max_m=float(cfg["geometry_link_field_distance_max_m"]),
        appearance_veto_distance=float(cfg["geometry_link_appearance_veto_distance"]),
        near_best_margin_m=float(cfg["geometry_link_near_best_margin_m"]),
    )
    # A record pair can be emitted by appearance, goal-zone, and geometry
    # candidate generators. Keep its best cost so a rejected edge is counted
    # once and cannot be retried under an identical member pair.
    pair_cost_by_members: Dict[Tuple[int, int], float] = {}
    for cost, i, j in pairs + goal_zone_pairs + geometry_pairs:
        member_pair = (min(int(i), int(j)), max(int(i), int(j)))
        pair_cost_by_members[member_pair] = min(
            float(cost),
            pair_cost_by_members.get(member_pair, float("inf")),
        )
    pairs = sorted((cost, member_pair[0], member_pair[1]) for member_pair, cost in pair_cost_by_members.items())
    # Only pairs that passed the goal-zone linker's dwell, appearance, and
    # co-occurrence rules are eligible for its relaxed 9 m keeper ceiling.
    relaxed_goal_zone_member_pairs = {(min(int(i), int(j)), max(int(i), int(j))) for _cost, i, j in goal_zone_pairs}
    breaks_s = cfg["period_breaks_s"] or ()
    break_detection = None
    if isinstance(breaks_s, str):
        if breaks_s != "auto":
            raise ValueError(f"period_breaks_s must be a list of seconds or 'auto', got {breaks_s!r}")
        break_detection = _detect_end_change(
            records,
            field_length_m,
            depth_m=float(cfg["goal_zone_depth_m"]),
            fps=float(cfg["fps"]),
            span_s=float(cfg["period_break_span_s"]),
            min_score=float(cfg["period_break_min_swap_score"]),
        )
        breaks_s = [break_detection["break_s"]] if break_detection["detected"] else []
    breaks_s = sorted(float(value) for value in breaks_s)
    periods = _record_periods(records, breaks_s, float(cfg["fps"]))
    linked_pair_count = len(pairs)
    pairs = [(cost, i, j) for cost, i, j in pairs if periods[i] == periods[j]]
    merge_diagnostics: Dict[str, Any] = {}
    labels = _merge_clusters(
        records,
        pairs,
        same_camera_overlap_tolerance_frames=int(cfg["same_camera_overlap_tolerance_frames"]),
        cross_camera_distance_max_m=float(cfg["cluster_cross_camera_distance_max_m"]),
        cross_camera_min_cooccurrence_frames=int(cfg["cluster_cross_camera_min_cooccurrence_frames"]),
        cross_camera_tail_bad_fraction_min=float(cfg["cluster_cross_camera_tail_bad_fraction_min"]),
        cross_camera_tail_min_consecutive_bad_frames=int(cfg["cluster_cross_camera_tail_min_consecutive_bad_frames"]),
        relaxed_cross_camera_distance_max_m=float(cfg["goal_zone_link_field_distance_max_m"]),
        relaxed_cross_camera_member_pairs=relaxed_goal_zone_member_pairs,
        diagnostics=merge_diagnostics,
    )
    period_relink: Dict[str, Any] = {"paired_identity_count": 0}
    if max(periods, default=0) > 0:
        labels, period_relink = _relink_periods(
            records,
            labels,
            periods,
            appearance_distance_max=float(cfg["appearance_distance_max"]),
            min_detections=int(cfg["period_relink_min_detections"]),
            same_camera_overlap_tolerance_frames=int(cfg["same_camera_overlap_tolerance_frames"]),
        )
    period_relink["cut_link_count"] = linked_pair_count - len(pairs)
    period_relink["breaks_s"] = breaks_s
    if break_detection is not None:
        period_relink["break_detection"] = break_detection
    identity_seeds: Dict[str, Any] | None = None
    player_by_label: Dict[int, str] = {}
    if seeds:
        seed_records, unresolved_tags = _resolve_seed_tags(
            seeds,
            {"left": left_detections, "right": right_detections},
            {(record.camera, int(record.key[1])): index for index, record in enumerate(records)},
            iou_min=float(cfg["seed_tag_iou_min"]),
        )
        labels, player_by_label, identity_seeds = _apply_identity_seeds(
            records,
            labels,
            seed_records,
            record_distance_max=float(cfg["seed_record_distance_max"]),
            cluster_share_min=float(cfg["seed_cluster_share_min"]),
            member_distance_max=float(cfg["seed_member_distance_max"]),
            override_margin=float(cfg["seed_override_margin"]),
            together_min=float(cfg["seed_together_min"]),
            same_camera_overlap_tolerance_frames=int(cfg["same_camera_overlap_tolerance_frames"]),
        )
        identity_seeds.update(
            tag_count=sum(len(tags) for tags in seeds.values()),
            unresolved_tag_count=int(unresolved_tags),
            player_global_ids={player: int(label) for label, player in sorted(player_by_label.items())},
        )

    clusters: Dict[int, Dict[str, List[TrackRecord]]] = defaultdict(lambda: defaultdict(list))
    left_to_global: Dict[int, int] = {}
    right_to_global: Dict[int, int] = {}
    for record, gid in zip(records, labels):
        clusters[int(gid)][record.camera].append(record)
        if record.camera == "left":
            left_to_global[int(record.key[1])] = int(gid)
        else:
            right_to_global[int(record.key[1])] = int(gid)

    # Short fragments carry no reliable embedding; keep them on the identity
    # surface as singletons (parity with the geometry associator, which gives
    # every local track a global id).
    next_gid = (max(clusters) if clusters else 0) + 1
    left_counts = _collect_person_track_counts(left_detections)
    right_counts = _collect_person_track_counts(right_detections)
    singleton_rows: List[Dict[str, Any]] = []
    for camera, leftovers in leftovers_by_camera.items():
        mapping = left_to_global if camera == "left" else right_to_global
        counts = left_counts if camera == "left" else right_counts
        for local_id in leftovers:
            mapping[int(local_id)] = next_gid
            singleton_rows.append(
                {
                    "global_player_id": int(next_gid),
                    "left_track_id": int(local_id) if camera == "left" else None,
                    "left_frames": int(counts.get(local_id, 0)) if camera == "left" else 0,
                    "right_track_id": int(local_id) if camera == "right" else None,
                    "right_frames": int(counts.get(local_id, 0)) if camera == "right" else 0,
                    "match_count": 0,
                    "median_distance_m": None,
                    "camera_support": "left" if camera == "left" else "right",
                    "left_member_track_ids": str(local_id) if camera == "left" else None,
                    "right_member_track_ids": str(local_id) if camera == "right" else None,
                }
            )
            next_gid += 1

    _annotate_detections_with_global_ids(left_detections, left_to_global)
    _annotate_detections_with_global_ids(right_detections, right_to_global)

    global_map = _build_reid_track_map(clusters) + singleton_rows
    timeline = _build_timeline(left_detections, right_detections, alignment)

    merged_track_count = len(records)
    identity_summary = {
        "mode": "reid",
        "duplicate_suppression": duplicate_suppression,
        "split": split_reports,
        "handoff_overlap_trim": handoff_overlap_trim,
        "merge_input_track_count": int(merged_track_count),
        "merge_cluster_count": int(len(clusters)),
        "singleton_fragment_count": int(len(singleton_rows)),
        "global_identity_count": int(len(clusters) + len(singleton_rows)),
        "candidate_pair_count": int(len(pairs)),
        "physics_rejected_pair_count": int(physics_rejected_pairs),
        "goal_zone_link_pair_count": int(len(goal_zone_pairs)),
        "period_relink": period_relink,
        "identity_seeds": identity_seeds,
        "geometry_link_pair_count": int(len(geometry_pairs)),
        "cluster_consistency_rejected_pair_count": int(merge_diagnostics.get("cross_camera_distance_rejections", 0)),
        "cluster_consistency_tail_rejected_pair_count": int(merge_diagnostics.get("cross_camera_tail_rejections", 0)),
        "cluster_consistency_tail_only_rejected_candidate_count": int(
            merge_diagnostics.get("cross_camera_tail_only_rejections", 0)
        ),
        "cluster_consistency_distinct_tail_violating_member_pair_count": int(
            len(merge_diagnostics.get("_cross_camera_tail_violating_member_pairs", []))
        ),
        "max_rejected_cross_camera_median_distance_m": (
            float(merge_diagnostics["max_rejected_cross_camera_median_distance_m"])
            if "max_rejected_cross_camera_median_distance_m" in merge_diagnostics
            else None
        ),
        "max_rejected_cross_camera_distance_m": (
            float(merge_diagnostics["max_rejected_cross_camera_distance_m"])
            if "max_rejected_cross_camera_distance_m" in merge_diagnostics
            else None
        ),
        "max_rejected_cross_camera_bad_fraction": (
            float(merge_diagnostics["max_rejected_cross_camera_bad_fraction"])
            if "max_rejected_cross_camera_bad_fraction" in merge_diagnostics
            else None
        ),
        "max_rejected_cross_camera_bad_run_frames": (
            int(merge_diagnostics["max_rejected_cross_camera_bad_run_frames"])
            if "max_rejected_cross_camera_bad_run_frames" in merge_diagnostics
            else None
        ),
        "feature_extraction_passes": int(feature_extraction_passes),
        "feature_passes_from_match_chunks": len(stored_passes),
        "unlinked_twin_count": _count_unlinked_twins(left_detections, right_detections, alignment),
        "teleport_event_count": _count_teleport_events(clusters),
        "settings": {key: cfg[key] for key in sorted(DEFAULT_IDENTITY_CONFIG)},
    }

    return {
        "left_to_global": left_to_global,
        "right_to_global": right_to_global,
        "global_track_map": global_map,
        "timeline": timeline,
        "identity_summary": identity_summary,
    }
