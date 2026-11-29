from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .dead_ball_filter import counted
from .pipeline_constants import FIELD_MAP_POLISHED_TRUST_STATES
from .team_detection import TEAM_ANALYTICS_IDS


def _allowed_trust_states(allowed_trust_states: Iterable[str] | None) -> set[str] | None:
    if allowed_trust_states is None:
        return {str(value) for value in FIELD_MAP_POLISHED_TRUST_STATES}
    return {str(value) for value in allowed_trust_states}


def _is_competitive_team_label(value: Any) -> bool:
    if value in TEAM_ANALYTICS_IDS:
        return True
    return isinstance(value, int)


def _touch_team(event: Dict[str, Any], team_map: Dict[int, Any]) -> Any:
    """Classifier touches carry the team at that moment (a keeper's resolved from their touches); proximity touches
    take the player's match team."""
    return event["team_id"] if "team_id" in event else team_map.get(int(event["player_id"]))


def _frames_with_ball(ball_timeline: List[Dict[str, Any]]) -> int:
    return sum(1 for frame in ball_timeline if frame.get("ball_detected", False) and frame.get("ball_xy_m"))


# Possession is "even" when team A's share is within this many points of 50%; otherwise the team with more had more of
# the ball (post_game_report shows only this call while the share itself is not validated).
POSSESSION_EVEN_BAND_PCT = 5.0


def possession_call(
    team_a_share_pct: Optional[float], even_band_pct: float = POSSESSION_EVEN_BAND_PCT
) -> Optional[str]:
    """Who had more of the ball: "even", "team_a" or "team_b" (None when the share is unknown)."""
    if team_a_share_pct is None:
        return None
    if abs(float(team_a_share_pct) - 50.0) <= even_band_pct:
        return "even"
    return "team_a" if team_a_share_pct > 50.0 else "team_b"


# Who had the ball is also told stretch by stretch: the labelled windows that checked the call are this long.
POSSESSION_SEGMENT_S = 300.0


def possession_segments(
    touch_events: List[Dict[str, Any]],
    team_map: Dict[int, Any],
    fps: float,
    n_frames: int,
    segment_s: float = POSSESSION_SEGMENT_S,
) -> List[Dict[str, Any]]:
    """Each team's frames on the ball in consecutive stretches of ``segment_s`` (a last stretch under half as long
    joins the one before), from each touch's hold (``segment_length_frames``)."""
    if fps <= 0 or n_frames <= 0:
        return []
    step = int(round(segment_s * fps))
    bounds = list(range(0, n_frames, step)) + [n_frames]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < step / 2:
        del bounds[-2]
    out = [{"start_frame": a, "end_frame": b, "team_a": 0, "team_b": 0} for a, b in zip(bounds, bounds[1:])]
    for event in touch_events:
        team = _touch_team(event, team_map)
        if team not in ("team_a", "team_b"):
            continue
        start = int(event["aligned_frame_index"])
        end = start + int(event.get("segment_length_frames") or 0)
        for seg in out:
            overlap = min(end, seg["end_frame"]) - max(start, seg["start_frame"])
            if overlap > 0:
                seg[team] += overlap
    return [
        {
            "start_s": round(seg["start_frame"] / fps, 1),
            "end_s": round(seg["end_frame"] / fps, 1),
            "frames": seg["end_frame"] - seg["start_frame"],
            "team_a_frames": seg["team_a"],
            "team_b_frames": seg["team_b"],
        }
        for seg in out
    ]


# A touch by the other team this close to the last one is a tackle (the ball barely moved), not a pass intercepted.
TACKLE_MAX_DISTANCE_M = 3.0


def classify_ball_moves(
    touches: Sequence[Mapping[str, Any]], tackle_max_m: float = TACKLE_MAX_DISTANCE_M
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """What happened between each two consecutive touches, as football stats count it.

    Each touch has ``frame``, ``player`` and ``team`` (None when unknown), ``xy`` (where the ball was, or None) and
    ``restart`` (the first touch after the ball went dead). For touch ``a`` then touch ``b``:

    - the same player: a dribble or a control, not a pass;
    - a teammate: a completed pass;
    - the other team, the ball having moved at least ``tackle_max_m``: a pass intercepted;
    - the other team, the ball having moved less: a tackle (``b`` won the ball from ``a``), not a pass;
    - ``b`` is the other team's restart: ``a``'s pass went out of play (unsuccessful); the same team's restart ends
      the move with no pass.

    Pairs with a player, team or (for a change of team) distance unknown are counted, not guessed."""
    moves: List[Dict[str, Any]] = []
    counts = {"pairs": 0, "same_player": 0, "unknown": 0}
    for a, b in zip(touches, touches[1:]):
        counts["pairs"] += 1
        teams_known = a.get("team") is not None and b.get("team") is not None
        if b.get("restart"):
            if teams_known and a["team"] != b["team"]:
                moves.append(_ball_move("pass", "out_of_play", a, b, None))
            continue
        if a.get("player") is None or b.get("player") is None or not teams_known:
            counts["unknown"] += 1
            continue
        if a["player"] == b["player"]:
            counts["same_player"] += 1
            continue
        distance = (
            float(np.hypot(b["xy"][0] - a["xy"][0], b["xy"][1] - a["xy"][1]))
            if a.get("xy") is not None and b.get("xy") is not None
            else None
        )
        if a["team"] == b["team"]:
            moves.append(_ball_move("pass", "completed", a, b, distance))
        elif distance is None:
            counts["unknown"] += 1
        elif distance >= tackle_max_m:
            moves.append(_ball_move("pass", "intercepted", a, b, distance))
        else:
            moves.append(_ball_move("tackle", "won", a, b, distance))
    return moves, counts


def _ball_move(
    kind: str, outcome: str, a: Mapping[str, Any], b: Mapping[str, Any], distance: Optional[float]
) -> Dict[str, Any]:
    return {
        "kind": kind,
        "outcome": outcome,
        "from_frame": int(a["frame"]),
        "to_frame": int(b["frame"]),
        "from_player": a.get("player"),
        "to_player": b.get("player"),
        "from_team": a.get("team"),
        "to_team": b.get("team"),
        "distance_m": None if distance is None else round(distance, 2),
    }


def passes_and_tackles_from_touches(
    touch_events: List[Dict[str, Any]],
    team_map: Dict[int, Any],
    long_ball_min_distance_m: float = 12.0,
    tackle_max_m: float = TACKLE_MAX_DISTANCE_M,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Pass and tackle events from the touch classifier's touches, as ``classify_ball_moves`` counts them (the same
    rules the touch-label scorer applies to the labels). No plausibility filter: every pair is a pass, a tackle, a
    dribble or unknown."""
    by_frame = {int(e["aligned_frame_index"]): e for e in touch_events}
    sequence = []
    for event in touch_events:
        team = _touch_team(event, team_map)
        sequence.append(
            {
                "frame": int(event["aligned_frame_index"]),
                "player": int(event["player_id"]),
                "team": team if _is_competitive_team_label(team) else None,
                "xy": event.get("ball_xy_m"),
                "restart": bool(event.get("restart")),
            }
        )
    moves, counts = classify_ball_moves(sequence, tackle_max_m)
    passes: List[Dict[str, Any]] = []
    tackles: List[Dict[str, Any]] = []
    for move in moves:
        a, b = by_frame[move["from_frame"]], by_frame[move["to_frame"]]
        if move["kind"] == "tackle":
            tackles.append(
                {
                    "aligned_frame_index": move["to_frame"],
                    "previous_touch_frame": move["from_frame"],
                    "won_by_player": move["to_player"],
                    "won_by_team": move["to_team"],
                    "lost_by_player": move["from_player"],
                    "lost_by_team": move["from_team"],
                    "distance_m": move["distance_m"],
                }
            )
            continue
        distance = move["distance_m"]
        passes.append(
            {
                "from_frame": move["from_frame"],
                "to_frame": move["to_frame"],
                "frame_gap_frames": move["to_frame"] - move["from_frame"],
                "from_player": move["from_player"],
                "to_player": move["to_player"],
                "from_team": move["from_team"],
                "to_team": move["to_team"],
                "same_team": move["outcome"] == "completed",
                "distance_m": distance,
                "pass_type": "long_ball"
                if distance is not None and distance >= long_ball_min_distance_m
                else "standard",
                "success": move["outcome"] == "completed",
                "outcome": move["outcome"],
                "from_ball_xy_m": a.get("ball_xy_m"),
                "to_ball_xy_m": b.get("ball_xy_m"),
                "from_player_xy_m": a.get("player_xy_m"),
                "to_player_xy_m": b.get("player_xy_m"),
            }
        )
    return (
        passes,
        tackles,
        {
            "rejected_pass_candidates_by_reason": {},
            "rejected_pass_candidates_total": 0,
            "touch_pairs": counts,
        },
    )


def team_ball_counts(
    touch_events: Sequence[Mapping[str, Any]],
    pass_events: Sequence[Mapping[str, Any]],
    tackle_events: Sequence[Mapping[str, Any]],
    team_map: Dict[int, Any],
) -> Dict[str, Dict[str, int]]:
    """Each team's touches, passes (completed, intercepted, out of play) and tackles won, as counted by
    ``classify_ball_moves``. A touch's team is the one the touch stage gave it (a keeper's resolved from their
    touches), else the player's match team. Only team_a and team_b are counted."""
    counts = {
        team: {"touches": 0, "passes": 0, "passes_completed": 0, "passes_intercepted": 0, "tackles_won": 0}
        for team in ("team_a", "team_b")
    }
    for event in touch_events:
        team = _touch_team(dict(event), team_map)
        if team in counts:
            counts[team]["touches"] += 1
    for event in pass_events:
        team = event.get("from_team")
        if team not in counts:
            continue
        counts[team]["passes"] += 1
        if event.get("success") is True:
            counts[team]["passes_completed"] += 1
        elif event.get("outcome") == "intercepted":
            counts[team]["passes_intercepted"] += 1
    for event in tackle_events:
        team = event.get("won_by_team")
        if team in counts:
            counts[team]["tackles_won"] += 1
    return counts


def compute_possession_and_touches(
    ball_timeline: List[Dict[str, Any]],
    field_map_timeline: Dict[str, Any],
    proximity_m: float = 2.0,
    min_possession_frames: int = 3,
    allowed_trust_states: Iterable[str] | None = None,
) -> Dict[str, Any]:
    """Compute trusted possession segments and touch events."""
    field_frames = field_map_timeline.get("frames", [])
    allowed_trust = _allowed_trust_states(allowed_trust_states)

    players_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for frame in field_frames:
        afi = int(frame.get("aligned_frame_index", -1))
        players: List[Dict[str, Any]] = []
        for player in frame.get("players", []):
            trust_state = player.get("trust_state")
            if allowed_trust is not None and trust_state is not None and str(trust_state) not in allowed_trust:
                continue
            players.append(player)
        players_by_frame[afi] = players

    player_possession_frames: Dict[int, int] = defaultdict(int)
    touch_events: List[Dict[str, Any]] = []
    frames_with_ball = 0
    rejected_short_segments = 0

    current_segment: List[Dict[str, Any]] = []
    confirmed_prev_possessor: Optional[int] = None

    def _flush_segment() -> None:
        nonlocal current_segment, confirmed_prev_possessor, rejected_short_segments
        if not current_segment:
            return
        segment_len = len(current_segment)
        gid = int(current_segment[0]["player_id"])
        if segment_len < int(min_possession_frames):
            rejected_short_segments += 1
            current_segment = []
            return

        player_possession_frames[gid] += segment_len
        if confirmed_prev_possessor != gid:
            first = current_segment[0]
            touch_events.append(
                {
                    "aligned_frame_index": int(first["aligned_frame_index"]),
                    "segment_end_frame": int(current_segment[-1]["aligned_frame_index"]),
                    "segment_length_frames": int(segment_len),
                    "player_id": gid,
                    "ball_xy_m": list(first["ball_xy_m"]),
                    "player_xy_m": list(first["player_xy_m"]),
                    "distance_m": float(first["distance_m"]),
                }
            )
        confirmed_prev_possessor = gid
        current_segment = []

    for ball_frame in ball_timeline:
        if not ball_frame.get("ball_detected", False):
            _flush_segment()
            continue

        afi = int(ball_frame.get("aligned_frame_index", -1))
        ball_xy = ball_frame.get("ball_xy_m")
        if not ball_xy:
            _flush_segment()
            continue

        frames_with_ball += 1
        ball_pos = np.asarray(ball_xy, dtype=np.float64)
        players = players_by_frame.get(afi, [])

        best_gid: Optional[int] = None
        best_dist = float("inf")
        best_player_xy: List[float] | None = None

        for player in players:
            gid = player.get("global_player_id")
            px = player.get("x_m")
            py = player.get("y_m")
            if gid is None or px is None or py is None:
                continue
            player_pos = np.asarray([px, py], dtype=np.float64)
            dist = float(np.linalg.norm(ball_pos - player_pos))
            if dist < best_dist:
                best_dist = dist
                best_gid = int(gid)
                best_player_xy = [float(px), float(py)]

        if best_gid is None or best_dist > float(proximity_m):
            _flush_segment()
            continue

        candidate = {
            "aligned_frame_index": afi,
            "player_id": best_gid,
            "ball_xy_m": [float(ball_pos[0]), float(ball_pos[1])],
            "player_xy_m": best_player_xy,
            "distance_m": float(best_dist),
        }

        if current_segment:
            previous = current_segment[-1]
            expected_next = int(previous["aligned_frame_index"]) + 1
            if previous["player_id"] != best_gid or afi != expected_next:
                _flush_segment()
        current_segment.append(candidate)

    _flush_segment()

    return {
        "player_possession": dict(player_possession_frames),
        "touch_events": touch_events,
        "frames_with_ball": frames_with_ball,
        "rejected_short_segments": int(rejected_short_segments),
    }


def detect_passes(
    touch_events: List[Dict[str, Any]],
    team_map: Dict[int, Any],
    min_pass_distance_m: float = 1.0,
    max_pass_gap_frames: int = 45,
    long_ball_min_distance_m: float = 12.0,
    max_long_ball_gap_frames: int = 90,
    max_pass_distance_m: float = 25.0,
) -> List[Dict[str, Any]]:
    passes, _ = detect_passes_with_stats(
        touch_events=touch_events,
        team_map=team_map,
        min_pass_distance_m=min_pass_distance_m,
        max_pass_gap_frames=max_pass_gap_frames,
        long_ball_min_distance_m=long_ball_min_distance_m,
        max_long_ball_gap_frames=max_long_ball_gap_frames,
        max_pass_distance_m=max_pass_distance_m,
    )
    return passes


def detect_passes_with_stats(
    touch_events: List[Dict[str, Any]],
    team_map: Dict[int, Any],
    min_pass_distance_m: float = 1.0,
    max_pass_gap_frames: int = 45,
    long_ball_min_distance_m: float = 12.0,
    max_long_ball_gap_frames: int = 90,
    max_pass_distance_m: float = 25.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Detect only plausible passes from consecutive trusted touch events."""
    passes: List[Dict[str, Any]] = []
    rejected: Dict[str, int] = defaultdict(int)

    for i in range(1, len(touch_events)):
        prev = touch_events[i - 1]
        curr = touch_events[i]

        from_player = int(prev["player_id"])
        to_player = int(curr["player_id"])
        if from_player == to_player:
            rejected["same_player"] += 1
            continue

        frame_gap = int(curr["aligned_frame_index"]) - int(prev["aligned_frame_index"])
        if frame_gap <= 0:
            rejected["non_monotonic_frames"] += 1
            continue

        from_xy = np.asarray(prev.get("ball_xy_m", [0, 0]), dtype=np.float64)
        to_xy = np.asarray(curr.get("ball_xy_m", [0, 0]), dtype=np.float64)
        distance = float(np.linalg.norm(to_xy - from_xy))

        if distance < float(min_pass_distance_m):
            rejected["micro_distance"] += 1
            continue
        if distance > float(max_pass_distance_m):
            rejected["beyond_max_distance"] += 1
            continue

        pass_type = "long_ball" if distance >= float(long_ball_min_distance_m) else "standard"
        max_gap = int(max_long_ball_gap_frames) if pass_type == "long_ball" else int(max_pass_gap_frames)
        if frame_gap > max_gap:
            rejected["excessive_gap"] += 1
            continue

        from_team = _touch_team(prev, team_map)
        to_team = _touch_team(curr, team_map)
        if not _is_competitive_team_label(from_team):
            from_team = None
        if not _is_competitive_team_label(to_team):
            to_team = None
        same_team: bool | None = None
        if from_team is not None and to_team is not None:
            same_team = from_team == to_team

        passes.append(
            {
                "from_frame": int(prev["aligned_frame_index"]),
                "to_frame": int(curr["aligned_frame_index"]),
                "frame_gap_frames": int(frame_gap),
                "from_player": from_player,
                "to_player": to_player,
                "from_team": from_team,
                "to_team": to_team,
                "same_team": same_team,
                "distance_m": distance,
                "pass_type": pass_type,
                "success": same_team,
                "from_ball_xy_m": [float(from_xy[0]), float(from_xy[1])],
                "to_ball_xy_m": [float(to_xy[0]), float(to_xy[1])],
                "from_player_xy_m": (
                    [float(prev["player_xy_m"][0]), float(prev["player_xy_m"][1])]
                    if prev.get("player_xy_m") is not None
                    else None
                ),
                "to_player_xy_m": (
                    [float(curr["player_xy_m"][0]), float(curr["player_xy_m"][1])]
                    if curr.get("player_xy_m") is not None
                    else None
                ),
            }
        )

    return passes, {
        "rejected_pass_candidates_by_reason": {key: int(value) for key, value in sorted(rejected.items())},
        "rejected_pass_candidates_total": int(sum(rejected.values())),
    }


def _assess_analytics_quality(
    team_map: Dict[int, Any],
    touch_events: List[Dict[str, Any]],
    team_stats_raw: Dict[int, Dict[str, Any]],
    pass_filter_stats: Dict[str, Any],
) -> Dict[str, Any]:
    warnings: List[str] = []
    touch_team_ids = [_touch_team(event, team_map) for event in touch_events]
    labeled_touch_team_ids = [team_id for team_id in touch_team_ids if _is_competitive_team_label(team_id)]

    if pass_filter_stats.get("rejected_pass_candidates_total", 0) > 0:
        warnings.append("implausible_pass_candidates_rejected")

    if touch_events and not labeled_touch_team_ids:
        warnings.append("team_labels_missing_on_touches")
    elif labeled_touch_team_ids:
        if (
            len(set(labeled_touch_team_ids)) < 2
            and len({team_id for team_id in team_map.values() if _is_competitive_team_label(team_id)}) >= 2
        ):
            warnings.append("team_labels_sparse_for_touches")
        touch_team_counts = Counter(labeled_touch_team_ids)
        dominant_touch_fraction = max(touch_team_counts.values()) / max(len(labeled_touch_team_ids), 1)
        if (
            dominant_touch_fraction > 0.9
            and len({team_id for team_id in team_map.values() if _is_competitive_team_label(team_id)}) >= 2
        ):
            warnings.append("team_possession_collapsed")

    team_stats_suppressed = any(
        warning in {"team_labels_missing_on_touches", "team_labels_sparse_for_touches", "team_possession_collapsed"}
        for warning in warnings
    )

    dominant_team_pct = 0.0
    if team_stats_raw:
        dominant_team_pct = max(float(stats.get("possession_pct", 0.0)) for stats in team_stats_raw.values())

    return {
        "low_confidence": bool(warnings),
        "warnings": warnings,
        "team_stats_suppressed": team_stats_suppressed,
        "touch_events_count": int(len(touch_events)),
        "labeled_touch_events_count": int(len(labeled_touch_team_ids)),
        "distinct_labeled_touch_teams": int(len(set(labeled_touch_team_ids))),
        "dominant_team_possession_pct": round(float(dominant_team_pct), 4),
        **pass_filter_stats,
    }


def compute_game_analytics(
    ball_timeline: List[Dict[str, Any]],
    field_map_timeline: Dict[str, Any],
    team_map: Dict[int, Any],
    fps: float = 30.0,
    proximity_m: float = 2.0,
    min_possession_frames: int = 3,
    min_pass_distance_m: float = 1.0,
    max_pass_gap_frames: int = 45,
    long_ball_min_distance_m: float = 12.0,
    max_long_ball_gap_frames: int = 90,
    max_pass_distance_m: float = 25.0,
    allowed_trust_states: Iterable[str] | None = None,
    touches: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Full analytics computation with trust-aware possession and pass gating.

    ``touches`` are the touch classifier's (``touch_detection.detect_touches``): each holds the ball for its team
    until the next. Without them, touches and possession come from ball-to-player proximity."""
    if touches is not None:
        touch_events = list(touches["touch_events"])
        # Dead-ball touches (dead_ball_filter) hold the ball for possession but are not counted.
        counted_touches = counted(touch_events)
        player_poss: Dict[int, int] = defaultdict(int)
        for event in touch_events:
            player_poss[int(event["player_id"])] += int(event["segment_length_frames"])
        possession_result = {"rejected_short_segments": 0}
        frames_with_ball = _frames_with_ball(ball_timeline)
        touch_model = dict(touches.get("model") or {})
    else:
        possession_result = compute_possession_and_touches(
            ball_timeline=ball_timeline,
            field_map_timeline=field_map_timeline,
            proximity_m=proximity_m,
            min_possession_frames=min_possession_frames,
            allowed_trust_states=allowed_trust_states,
        )
        player_poss = possession_result["player_possession"]
        touch_events = possession_result["touch_events"]
        counted_touches = touch_events
        frames_with_ball = possession_result["frames_with_ball"]
        touch_model = {"detector": "proximity"}

    if touches is not None:
        pass_events, tackle_events, pass_filter_stats = passes_and_tackles_from_touches(
            counted_touches, team_map, long_ball_min_distance_m=long_ball_min_distance_m
        )
    else:
        pass_events, pass_filter_stats = detect_passes_with_stats(
            touch_events=touch_events,
            team_map=team_map,
            min_pass_distance_m=min_pass_distance_m,
            max_pass_gap_frames=max_pass_gap_frames,
            long_ball_min_distance_m=long_ball_min_distance_m,
            max_long_ball_gap_frames=max_long_ball_gap_frames,
            max_pass_distance_m=max_pass_distance_m,
        )
        tackle_events = []

    player_analytics: Dict[int, Dict[str, Any]] = {}
    all_gids = set(team_map.keys()) | set(player_poss.keys())

    passes_from: Dict[int, int] = defaultdict(int)
    passes_completed: Dict[int, int] = defaultdict(int)
    for event in pass_events:
        passes_from[int(event["from_player"])] += 1
        if event["success"] is True:
            passes_completed[int(event["from_player"])] += 1

    touches_per_player: Dict[int, int] = defaultdict(int)
    for event in counted_touches:
        touches_per_player[int(event["player_id"])] += 1
    tackles_won: Dict[int, int] = defaultdict(int)
    tackles_lost: Dict[int, int] = defaultdict(int)
    for event in tackle_events:
        tackles_won[int(event["won_by_player"])] += 1
        tackles_lost[int(event["lost_by_player"])] += 1

    for gid in sorted(all_gids):
        poss_frames = int(player_poss.get(gid, 0))
        touches = int(touches_per_player.get(gid, 0))
        attempted = int(passes_from.get(gid, 0))
        completed = int(passes_completed.get(gid, 0))

        player_analytics[int(gid)] = {
            "possession_frames": poss_frames,
            "possession_time_s": float(poss_frames / fps) if fps > 0 else 0.0,
            "possession_pct": float(poss_frames / frames_with_ball * 100) if frames_with_ball > 0 else 0.0,
            "touches": touches,
            "passes_attempted": attempted,
            "passes_completed": completed,
            "pass_accuracy_pct": float(completed / attempted * 100) if attempted > 0 else 0.0,
            "tackles_won": int(tackles_won.get(gid, 0)),
            "tackles_lost": int(tackles_lost.get(gid, 0)),
        }

    team_frames: Dict[Any, int] = defaultdict(int)
    if touches is not None:
        for event in touch_events:
            tid = _touch_team(event, team_map)
            if _is_competitive_team_label(tid):
                team_frames[tid] += int(event["segment_length_frames"])
    else:
        for gid, frames in player_poss.items():
            tid = team_map.get(gid)
            if _is_competitive_team_label(tid):
                team_frames[tid] += int(frames)

    total_team_frames = sum(team_frames.values())
    team_stats_raw: Dict[Any, Dict[str, Any]] = {}
    competitive_team_ids = [team_id for team_id in team_map.values() if _is_competitive_team_label(team_id)]
    for tid in sorted(set(competitive_team_ids), key=lambda value: str(value)):
        tf = int(team_frames.get(tid, 0))
        team_stats_raw[tid] = {
            "possession_frames": tf,
            "possession_time_s": float(tf / fps) if fps > 0 else 0.0,
            "possession_pct": float(tf / total_team_frames * 100) if total_team_frames > 0 else 0.0,
        }

    quality = _assess_analytics_quality(
        team_map=team_map,
        touch_events=touch_events,
        team_stats_raw=team_stats_raw,
        pass_filter_stats=pass_filter_stats,
    )
    team_stats = {} if quality["team_stats_suppressed"] else team_stats_raw

    successful_passes = sum(1 for event in pass_events if event["success"] is True)
    turnovers = sum(1 for event in pass_events if event["success"] is False)
    unknown_team_passes = sum(1 for event in pass_events if event["success"] is None)

    n_frames = max((int(frame.get("aligned_frame_index", -1)) for frame in ball_timeline), default=-1) + 1
    return {
        "player_analytics": player_analytics,
        "team_stats": team_stats,
        "possession_segments": possession_segments(touch_events, team_map, fps, n_frames),
        "team_stats_raw": team_stats_raw,
        # Raw counts per team; the report decides whether any of them may be shown.
        "team_ball_stats": team_ball_counts(counted_touches, pass_events, tackle_events, team_map)
        if touches is not None
        else None,
        "pass_events": pass_events,
        "tackle_events": tackle_events,
        "touch_events": touch_events,
        "quality": {
            **quality,
            "rejected_short_possession_segments": int(possession_result["rejected_short_segments"]),
            "touch_model": touch_model,
        },
        "summary": {
            "total_passes": len(pass_events),
            "successful_passes": successful_passes,
            "turnovers": turnovers,
            "unknown_team_passes": unknown_team_passes,
            "total_touches": len(counted_touches),
            "total_tackles": len(tackle_events),
            "ball_detected_frames": frames_with_ball,
            "low_confidence": bool(quality["low_confidence"]),
            "warnings": list(quality["warnings"]),
        },
    }
