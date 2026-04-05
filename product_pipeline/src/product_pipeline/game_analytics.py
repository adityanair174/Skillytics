from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def compute_possession_and_touches(
    ball_timeline: List[Dict[str, Any]],
    field_map_timeline: Dict[str, Any],
    proximity_m: float = 2.0,
    min_possession_frames: int = 3,
) -> Dict[str, Any]:
    """Compute ball possession and touch events from ball + player position timelines.

    Returns:
        {
            "player_possession": {global_player_id: {"frames": int, "time_s": float, "touches": int}},
            "team_possession": {team_id: {"frames": int, "pct": float}},
            "touch_events": [{frame, player_id, ball_xy_m, player_xy_m}],
        }
    """
    field_frames = field_map_timeline.get("frames", [])

    # Index player positions by aligned_frame_index
    players_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for frame in field_frames:
        afi = int(frame.get("aligned_frame_index", -1))
        players_by_frame[afi] = list(frame.get("players", []))

    player_possession_frames: Dict[int, int] = defaultdict(int)
    touch_events: List[Dict[str, Any]] = []
    prev_possessor: Optional[int] = None
    frames_with_ball = 0

    for ball_frame in ball_timeline:
        if not ball_frame.get("ball_detected", False):
            prev_possessor = None
            continue

        afi = int(ball_frame.get("aligned_frame_index", -1))
        ball_xy = ball_frame.get("ball_xy_m")
        if not ball_xy:
            prev_possessor = None
            continue

        ball_pos = np.array(ball_xy, dtype=np.float64)
        players = players_by_frame.get(afi, [])
        frames_with_ball += 1

        # Find nearest player
        best_gid = None
        best_dist = float("inf")
        best_player_xy = None

        for player in players:
            gid = player.get("global_player_id")
            px = player.get("x_m")
            py = player.get("y_m")
            if gid is None or px is None or py is None:
                continue
            player_pos = np.array([px, py], dtype=np.float64)
            dist = float(np.linalg.norm(ball_pos - player_pos))
            if dist < best_dist:
                best_dist = dist
                best_gid = int(gid)
                best_player_xy = [float(px), float(py)]

        if best_gid is not None and best_dist <= proximity_m:
            player_possession_frames[best_gid] += 1

            # Touch = possession changes to this player
            if prev_possessor != best_gid:
                touch_events.append({
                    "aligned_frame_index": afi,
                    "player_id": best_gid,
                    "ball_xy_m": [float(ball_pos[0]), float(ball_pos[1])],
                    "player_xy_m": best_player_xy,
                    "distance_m": float(best_dist),
                })
            prev_possessor = best_gid
        else:
            prev_possessor = None

    return {
        "player_possession": dict(player_possession_frames),
        "touch_events": touch_events,
        "frames_with_ball": frames_with_ball,
    }


def detect_passes(
    touch_events: List[Dict[str, Any]],
    team_map: Dict[int, int],
) -> List[Dict[str, Any]]:
    """Detect passes from consecutive touch events.

    A pass = player A touches ball, then player B touches ball.
    If same team -> successful pass. Different team -> turnover.
    """
    passes: List[Dict[str, Any]] = []

    for i in range(1, len(touch_events)):
        prev = touch_events[i - 1]
        curr = touch_events[i]

        from_player = prev["player_id"]
        to_player = curr["player_id"]

        if from_player == to_player:
            continue

        from_team = team_map.get(from_player)
        to_team = team_map.get(to_player)
        same_team = from_team is not None and from_team == to_team

        from_xy = np.array(prev.get("ball_xy_m", [0, 0]), dtype=np.float64)
        to_xy = np.array(curr.get("ball_xy_m", [0, 0]), dtype=np.float64)
        distance = float(np.linalg.norm(to_xy - from_xy))

        passes.append({
            "from_frame": prev["aligned_frame_index"],
            "to_frame": curr["aligned_frame_index"],
            "from_player": from_player,
            "to_player": to_player,
            "from_team": from_team,
            "to_team": to_team,
            "same_team": same_team,
            "distance_m": distance,
            "success": same_team,
        })

    return passes


def compute_game_analytics(
    ball_timeline: List[Dict[str, Any]],
    field_map_timeline: Dict[str, Any],
    team_map: Dict[int, int],
    fps: float = 30.0,
    proximity_m: float = 2.0,
) -> Dict[str, Any]:
    """Full analytics computation: possession, touches, passes, team stats."""
    possession_result = compute_possession_and_touches(
        ball_timeline=ball_timeline,
        field_map_timeline=field_map_timeline,
        proximity_m=proximity_m,
    )

    player_poss = possession_result["player_possession"]
    touch_events = possession_result["touch_events"]
    frames_with_ball = possession_result["frames_with_ball"]

    # Detect passes
    pass_events = detect_passes(touch_events, team_map)

    # Per-player analytics
    player_analytics: Dict[int, Dict[str, Any]] = {}

    # Collect all player IDs from team_map and possession
    all_gids = set(team_map.keys()) | set(player_poss.keys())

    # Count passes per player
    passes_from: Dict[int, int] = defaultdict(int)
    passes_completed: Dict[int, int] = defaultdict(int)
    for p in pass_events:
        passes_from[p["from_player"]] += 1
        if p["success"]:
            passes_completed[p["from_player"]] += 1

    # Count touches per player
    touches_per_player: Dict[int, int] = defaultdict(int)
    for t in touch_events:
        touches_per_player[t["player_id"]] += 1

    for gid in sorted(all_gids):
        poss_frames = player_poss.get(gid, 0)
        touches = touches_per_player.get(gid, 0)
        attempted = passes_from.get(gid, 0)
        completed = passes_completed.get(gid, 0)

        player_analytics[gid] = {
            "possession_frames": poss_frames,
            "possession_time_s": float(poss_frames / fps) if fps > 0 else 0.0,
            "possession_pct": float(poss_frames / frames_with_ball * 100) if frames_with_ball > 0 else 0.0,
            "touches": touches,
            "passes_attempted": attempted,
            "passes_completed": completed,
            "pass_accuracy_pct": float(completed / attempted * 100) if attempted > 0 else 0.0,
        }

    # Team-level stats
    team_frames: Dict[int, int] = defaultdict(int)
    for gid, frames in player_poss.items():
        tid = team_map.get(gid)
        if tid is not None:
            team_frames[tid] += frames

    total_team_frames = sum(team_frames.values())
    team_stats: Dict[int, Dict[str, Any]] = {}
    for tid in sorted(set(team_map.values())):
        tf = team_frames.get(tid, 0)
        team_stats[tid] = {
            "possession_frames": tf,
            "possession_time_s": float(tf / fps) if fps > 0 else 0.0,
            "possession_pct": float(tf / total_team_frames * 100) if total_team_frames > 0 else 0.0,
        }

    return {
        "player_analytics": player_analytics,
        "team_stats": team_stats,
        "pass_events": pass_events,
        "touch_events": touch_events,
        "summary": {
            "total_passes": len(pass_events),
            "successful_passes": sum(1 for p in pass_events if p["success"]),
            "turnovers": sum(1 for p in pass_events if not p["success"]),
            "total_touches": len(touch_events),
            "ball_detected_frames": frames_with_ball,
        },
    }
