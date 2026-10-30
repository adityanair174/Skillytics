"""Practice sessions: individual players on the pitch, no sides.

A match needs Team A / Team B before its players count, because team seeds are
what separate players from referees and staff. A practice or kickabout has no
sides to seed, so it decides who is a player from behaviour on the pitch alone:
seen long enough, on the minimap often enough, and actually moving. The last rule
is what keeps people sitting by the goal out of the player list.

Team statistics (possession, passing) do not exist in a practice session; the
post-game report marks them not applicable instead of withheld-for-quality.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

from .team_detection import DEFAULT_TEAM_DETECTION_CONFIG, _compute_presence_ratio_by_gid

MATCH = "match"
PRACTICE = "practice"
SESSION_TYPES = (MATCH, PRACTICE)

DEFAULT_PRACTICE_CONFIG: Dict[str, Any] = {
    "core_player_min_frames": DEFAULT_TEAM_DETECTION_CONFIG["core_player_min_frames"],
    "core_player_min_presence_ratio": DEFAULT_TEAM_DETECTION_CONFIG["core_player_min_presence_ratio"],
    # Walking is ~60-80 m/min; anyone below this over their whole time on the minimap is not playing.
    "core_player_min_distance_per_min_m": 10.0,
    # Jitter and brief ID swaps can fake distance for someone sitting down, but not a sustained pace:
    # on the 2026-10-10 practice a sitting group reached 1.08 m/s, every player 2.3-4.0 m/s.
    "core_player_min_sustained_top_speed_mps": 1.5,
}


def practice_core_players(
    player_metrics: Iterable[Mapping[str, Any]],
    polished_field_map_timeline: Mapping[str, Any] | None,
    config: Mapping[str, Any] | None = None,
) -> Dict[int, Dict[str, Any]]:
    """Per global id: whether it is a core player of the practice session, and why not."""
    cfg = {**DEFAULT_PRACTICE_CONFIG, **dict(config or {})}
    presence_by_gid = _compute_presence_ratio_by_gid(dict(polished_field_map_timeline or {}))
    flags: Dict[int, Dict[str, Any]] = {}
    for row in player_metrics:
        if row.get("global_player_id") is None:
            continue
        gid = int(row["global_player_id"])
        frames_seen = int(row.get("frames_seen") or 0)
        presence = float(presence_by_gid.get(gid, 0.0))
        pace = row.get("distance_per_min_m")
        pace = float(pace) if pace is not None else None
        top = row.get("sustained_top_speed_mps")
        top = float(top) if top is not None else None
        if frames_seen < int(cfg["core_player_min_frames"]):
            reason = "low_frames_seen"
        elif presence < float(cfg["core_player_min_presence_ratio"]):
            reason = "low_polished_presence"
        elif (
            pace is None
            or pace < float(cfg["core_player_min_distance_per_min_m"])
            or (top is not None and top < float(cfg["core_player_min_sustained_top_speed_mps"]))
        ):
            reason = "stationary_not_playing"
        else:
            reason = None
        flags[gid] = {
            "is_core_player": reason is None,
            "filtered_reason": reason,
            "frames_seen": frames_seen,
            "presence_ratio": presence,
            "distance_per_min_m": pace,
            "sustained_top_speed_mps": top,
        }
    return flags
