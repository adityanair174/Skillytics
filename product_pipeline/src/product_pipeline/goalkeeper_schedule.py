"""Keeper-slot scheduling: a game has exactly two goalkeeper slots.

The per-identity goal-zone dwell rule labels every entity that loiters near a
goal (bystanders, end-of-clip crowds, keeper fragments) as a goalkeeper. This
module encodes the game's actual structure: per goal, per time window, at most
ONE identity keeps that goal — the one with the highest goal-zone dwell in the
window. Everything else near the goal keeps its team label.

The schedule is also the honest source for "who is a goalkeeper at all":
an identity is keeper-flavored in proportion to the time it was ELECTED, not
in proportion to how much of its own (possibly 9-second) life it spent
standing near a goal.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

LEFT_GOAL = "left_goal"
RIGHT_GOAL = "right_goal"


def compute_goalkeeper_schedule(
    field_map_timeline: Dict[str, Any] | None,
    field_length_m: float | None,
    *,
    goal_zone_depth_m: float = 6.0,
    window_frames: int = 150,
    min_window_dwell_ratio: float = 0.4,
    min_window_zone_frames: int = 30,
) -> Dict[str, Any]:
    """Elect at most one keeper per goal per window; merge adjacent windows.

    Returns {"segments": {goal: [{gid,start,end}]}, "intervals_by_gid":
    {gid: [(start, end)]}, "elected_frames_by_gid": {gid: n}} in aligned
    frame indices (end exclusive).
    """
    empty: Dict[str, Any] = {
        "segments": {LEFT_GOAL: [], RIGHT_GOAL: []},
        "intervals_by_gid": {},
        "elected_frames_by_gid": {},
        "settings": {
            "goal_zone_depth_m": float(goal_zone_depth_m),
            "window_frames": int(window_frames),
            "min_window_dwell_ratio": float(min_window_dwell_ratio),
            "min_window_zone_frames": int(min_window_zone_frames),
        },
    }
    if not field_map_timeline or field_length_m is None or field_length_m <= 2 * goal_zone_depth_m:
        return empty

    frames = field_map_timeline.get("frames", [])
    if not frames:
        return empty
    total_frames = max(int(f.get("aligned_frame_index", i)) for i, f in enumerate(frames)) + 1
    window_frames = max(1, int(window_frames))
    n_windows = (total_frames + window_frames - 1) // window_frames

    # per window, per goal: gid -> frames observed inside that goal zone
    zone_counts: List[Dict[str, Dict[int, int]]] = [
        {LEFT_GOAL: defaultdict(int), RIGHT_GOAL: defaultdict(int)} for _ in range(n_windows)
    ]
    for frame in frames:
        fi = int(frame.get("aligned_frame_index", -1))
        if fi < 0:
            continue
        w = min(fi // window_frames, n_windows - 1)
        for player in frame.get("players", []):
            gid = player.get("global_player_id")
            x_m = player.get("x_m")
            if gid is None or x_m is None:
                continue
            if float(x_m) < goal_zone_depth_m:
                zone_counts[w][LEFT_GOAL][int(gid)] += 1
            elif float(x_m) > float(field_length_m) - goal_zone_depth_m:
                zone_counts[w][RIGHT_GOAL][int(gid)] += 1

    # elect per window, then merge adjacent same-electee windows into segments
    segments: Dict[str, List[Dict[str, int]]] = {LEFT_GOAL: [], RIGHT_GOAL: []}
    for goal in (LEFT_GOAL, RIGHT_GOAL):
        current: Dict[str, int] | None = None
        for w in range(n_windows):
            counts = zone_counts[w][goal]
            elected = None
            if counts:
                gid, zone_frames = max(counts.items(), key=lambda kv: kv[1])
                if (
                    zone_frames >= int(min_window_zone_frames)
                    and zone_frames >= float(min_window_dwell_ratio) * window_frames
                ):
                    elected = int(gid)
            start = w * window_frames
            end = min((w + 1) * window_frames, total_frames)
            if elected is not None and current is not None and current["gid"] == elected:
                current["end"] = end
            else:
                if current is not None:
                    segments[goal].append(current)
                current = {"gid": elected, "start": start, "end": end} if elected is not None else None
        if current is not None:
            segments[goal].append(current)

    # Bridge one-window holes between segments of the same electee (keeper
    # briefly stepping out of the zone should not flicker their role).
    for goal in (LEFT_GOAL, RIGHT_GOAL):
        merged: List[Dict[str, int]] = []
        for seg in segments[goal]:
            if (
                merged
                and merged[-1]["gid"] == seg["gid"]
                and seg["start"] - merged[-1]["end"] <= window_frames
            ):
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(dict(seg))
        segments[goal] = merged

    intervals_by_gid: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    elected_frames_by_gid: Dict[int, int] = defaultdict(int)
    for goal in (LEFT_GOAL, RIGHT_GOAL):
        for seg in segments[goal]:
            intervals_by_gid[int(seg["gid"])].append((int(seg["start"]), int(seg["end"])))
            elected_frames_by_gid[int(seg["gid"])] += int(seg["end"]) - int(seg["start"])

    result = dict(empty)
    result["segments"] = segments
    result["intervals_by_gid"] = {gid: sorted(iv) for gid, iv in intervals_by_gid.items()}
    result["elected_frames_by_gid"] = dict(elected_frames_by_gid)
    return result


def summarize_goalkeeper_schedule(schedule: Dict[str, Any] | None) -> Dict[str, int]:
    """Return identity and active-slot counts for audit/manifest surfaces."""
    if not schedule:
        return {
            "scheduled_goalkeeper_identity_count": 0,
            "active_goalkeeper_slot_count_max": 0,
            "active_goalkeeper_identity_count_max": 0,
        }

    segments = schedule.get("segments") or {}
    intervals_by_gid = schedule.get("intervals_by_gid") or {}
    boundaries: set[int] = set()
    for goal_segments in segments.values():
        for seg in goal_segments or []:
            boundaries.add(int(seg.get("start", 0)))
            boundaries.add(int(seg.get("end", 0)))

    max_slots = 0
    max_unique = 0
    for frame_index in sorted(boundaries):
        active_slots = 0
        active_gids: set[int] = set()
        for goal_segments in segments.values():
            for seg in goal_segments or []:
                start = int(seg.get("start", 0))
                end = int(seg.get("end", 0))
                if start <= frame_index < end:
                    active_slots += 1
                    active_gids.add(int(seg["gid"]))
                    break
        max_slots = max(max_slots, active_slots)
        max_unique = max(max_unique, len(active_gids))

    return {
        "scheduled_goalkeeper_identity_count": int(len(intervals_by_gid)),
        "active_goalkeeper_slot_count_max": int(max_slots),
        "active_goalkeeper_identity_count_max": int(max_unique),
    }


def is_keeper_at(intervals_by_gid: Dict[int, List[Tuple[int, int]]], gid: int, aligned_frame: int) -> bool:
    intervals = intervals_by_gid.get(int(gid), intervals_by_gid.get(str(int(gid)), []))
    for start, end in intervals:
        if start <= aligned_frame < end:
            return True
    return False
