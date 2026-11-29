"""Touches from ball contact: where the ball's velocity changes next to a player, kept by a learned classifier.

The proximity rule (``game_analytics.compute_possession_and_touches``) starts a touch whenever the nearest player
within 2 m changes: a ball rolling past two players reads as two touches, and a ball hidden at a player's feet as
none. Against hand-labelled touches (docs/agent-playbooks/ball-events-benchmark-v1.md) it put team possession up to
16 points off. Here a touch candidate is a peak in the ball's velocity change with a team player within reach. Fourteen
features describe it, and a logistic regression trained on labelled QF-1 minutes keeps the real ones
(``configs/touch_classifier.v1.json``; research version in ``research/touch_classifier.py``).

Each touch holds the ball for its team until the next touch, at most ``max_hold_s``: that is team possession.

A stoppage rule drops candidates while play is stopped: when the median speed of the team players, over
``stoppage_span_s`` either side, is under ``stoppage_max_team_speed_mps`` (players nearly standing while the ball is
knocked about). Long enough that a slow build-up from the back does not count (benchmark playbook, rounds 11-13).

Times are in seconds and become frames at the run's frame rate. The model was trained at 30 fps; its config lists the
frame rates it was checked at, and a run at another rate is marked unvalidated.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .dead_ball_filter import DeadBallModel, load_dead_ball_model, mark_dead_balls
from .team_detection import GOALKEEPER, TEAM_A, TEAM_B, UNASSIGNED

DEFAULT_TOUCH_MODEL_PATH = Path(__file__).resolve().parents[2] / "configs" / "touch_classifier.v1.json"
TOUCH_MODEL_SCHEMA = "touch_classifier/1"
# Only these players can touch the ball: not referees, staff or unassigned fragments.
TOUCH_TEAMS = (TEAM_A, TEAM_B, GOALKEEPER)
# The same projections as field_positions_timeline.json, which the model was trained on.
POSITION_QUALITIES = frozenset({"exact", "degraded"})
FEATURES = (
    "log_change",
    "log_speed_before",
    "log_speed_after",
    "angle",
    "d_nearest",
    "d_gap_2nd",
    "n_within_2m",
    "ball_seen_frac",
    "ball_seen_now",
    "prev_gap_s",
    "next_gap_s",
    "local_max",
    "player_speed",
    "edge_m",
)
CROWD_RADIUS_M = 2.0  # n_within_2m
MAX_GAP_FEATURE_S = 2.0  # prev_gap_s / next_gap_s are capped here
FPS_TOLERANCE = 0.5
KEEPER_FALLBACK_WINDOW_S = 300.0


@dataclass(frozen=True)
class TouchModel:
    name: str
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray  # intercept, then one weight per standardised feature
    threshold: float
    # Candidates: the ball track and where its velocity changes.
    gap_fill_s: float
    smooth_s: float
    lag_s: float
    min_velocity_change_mps: float
    peak_window_s: float
    reach_m: float
    seen_window_s: float
    # Decisions: one touch per contact, a dribble is one spell, possession per touch.
    merge_s: float
    spell_s: float
    max_hold_s: float
    validated_fps: Tuple[float, ...]
    validation: Mapping[str, Any]
    # Stoppages: no touch while the team median speed over +- span is under this (None: off).
    stoppage_span_s: Optional[float] = None
    stoppage_max_team_speed_mps: Optional[float] = None
    # Dead balls: decided touches judged with their neighbours and marked dead_ball (dead_ball_filter; None: off).
    dead_ball: Optional[DeadBallModel] = None

    def probability(self, rows: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z = self.weights[0] + ((rows - self.mean) / self.std) @ self.weights[1:]
            return 1.0 / (1.0 + np.exp(-z))

    def validated_at(self, fps: float) -> bool:
        return any(abs(float(fps) - rate) <= FPS_TOLERANCE for rate in self.validated_fps)


def load_touch_model(path: Path | None = None, with_dead_ball: bool = True) -> TouchModel:
    """The touch classifier, and its dead-ball model (``decisions.dead_ball.model``, beside it) unless
    ``with_dead_ball`` is off (research that judges the dead-ball filter itself needs the touches without it)."""
    path = Path(path or DEFAULT_TOUCH_MODEL_PATH)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != TOUCH_MODEL_SCHEMA:
        raise ValueError(f"{path}: schema must be {TOUCH_MODEL_SCHEMA}")
    if list(payload["features"]) != list(FEATURES):
        raise ValueError(f"{path}: features differ from touch_detection.FEATURES")
    candidates, decisions = payload["candidates"], payload["decisions"]
    return TouchModel(
        name=str(payload["name"]),
        mean=np.asarray(payload["standardise"]["mean"], dtype=np.float64),
        std=np.asarray(payload["standardise"]["std"], dtype=np.float64),
        weights=np.asarray(payload["weights"], dtype=np.float64),
        threshold=float(decisions["threshold"]),
        gap_fill_s=float(candidates["gap_fill_s"]),
        smooth_s=float(candidates["smooth_s"]),
        lag_s=float(candidates["lag_s"]),
        min_velocity_change_mps=float(candidates["min_velocity_change_mps"]),
        peak_window_s=float(candidates["peak_window_s"]),
        reach_m=float(candidates["reach_m"]),
        seen_window_s=float(candidates["seen_window_s"]),
        merge_s=float(decisions["merge_s"]),
        spell_s=float(decisions["spell_s"]),
        max_hold_s=float(decisions["max_hold_s"]),
        validated_fps=tuple(float(v) for v in payload["validated_fps"]),
        validation=dict(payload.get("validation") or {}),
        stoppage_span_s=_optional_float((decisions.get("stoppage") or {}).get("span_s")),
        stoppage_max_team_speed_mps=_optional_float((decisions.get("stoppage") or {}).get("max_team_speed_mps")),
        dead_ball=(
            load_dead_ball_model(path.parent / str(decisions["dead_ball"]["model"]))
            if with_dead_ball and (decisions.get("dead_ball") or {}).get("model")
            else None
        ),
    )


def _optional_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _frames(seconds: float, fps: float) -> int:
    return max(1, int(round(seconds * fps)))


def ball_track(
    ball_timeline: Sequence[Mapping[str, Any]], n: int, gap_fill_frames: int, smooth_frames: int
) -> Tuple[np.ndarray, np.ndarray]:
    """(n, 2) ball positions in metres, NaN where unknown (detections, short gaps filled, smoothed), and whether
    the ball was detected at each aligned frame."""
    xy = np.full((n, 2), np.nan)
    seen = np.zeros(n, dtype=bool)
    for frame in ball_timeline:
        i = int(frame.get("aligned_frame_index", -1))
        if 0 <= i < n and frame.get("ball_detected"):
            seen[i] = True
            if frame.get("ball_xy_m") is not None:
                xy[i] = frame["ball_xy_m"]
    idx = np.flatnonzero(~np.isnan(xy[:, 0]))
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= gap_fill_frames + 1:
            t = np.linspace(0.0, 1.0, b - a + 1)[1:-1, None]
            xy[a + 1 : b] = xy[a] * (1 - t) + xy[b] * t
    k = smooth_frames
    if k > 1:
        out = np.full_like(xy, np.nan)
        for i in range(n):
            window = xy[max(0, i - k // 2) : i + k // 2 + 1]
            if not np.isnan(window[:, 0]).any():
                out[i] = window.mean(axis=0)
        xy = out
    return xy, seen


def velocity_change(xy: np.ndarray, lag: int, fps: float) -> np.ndarray:
    """|v_after - v_before| in m/s at each frame (NaN where either side is unknown)."""
    n = len(xy)
    change = np.full(n, np.nan)
    for i in range(lag, n - lag):
        before = (xy[i] - xy[i - lag]) * fps / lag
        after = (xy[i + lag] - xy[i]) * fps / lag
        change[i] = float(np.hypot(*(after - before)))
    return change


def contact_frames(change: np.ndarray, min_change_mps: float, window: int) -> List[int]:
    """Frames where the change is over the threshold and the largest within +- ``window``."""
    peaks: List[int] = []
    for i, value in enumerate(change):
        if not value >= min_change_mps:
            continue
        if value >= np.nanmax(change[max(0, i - window) : i + window + 1]) and not (peaks and i - peaks[-1] <= window):
            peaks.append(i)
    return peaks


def touch_team_map_of(team_identification: Optional[Mapping[str, Any]]) -> Dict[int, str]:
    """``team_detection``'s ``touch_team_map`` (JSON keys back to ints); empty when the option was off."""
    raw = (team_identification or {}).get("touch_team_map") or {}
    return {int(gid): str(team) for gid, team in raw.items() if team is not None}


def with_touch_teams(
    position_frames: Iterable[Mapping[str, Any]], touch_team_map: Optional[Mapping[int, str]]
) -> Iterable[Mapping[str, Any]]:
    """Field-positions frames with each teamless player (no team, or the neutral ``unassigned`` that ``run_game``
    renders them as) given their touch team (``team_detection``'s ``touch_team_map``: split-off pieces of a player's
    track), for the touch stage only. Frames are copied where a player changes, never edited."""
    if not touch_team_map:
        yield from position_frames
        return

    def touch_team(player: Mapping[str, Any]) -> Optional[str]:
        gid = player.get("global_player_id")
        if player.get("team_id") not in (None, UNASSIGNED) or gid is None:
            return None
        return touch_team_map.get(int(gid))

    for frame in position_frames:
        players = frame.get("players", [])
        if any(touch_team(p) is not None for p in players):
            players = [dict(p, team_id=touch_team(p)) if touch_team(p) is not None else p for p in players]
            frame = dict(frame, players=players)
        yield frame


def players_at(frame: Mapping[str, Any]) -> Dict[int, Tuple[float, float, Optional[str]]]:
    """Each player's position (mean over cameras) and team (first camera's) at one field-positions frame."""
    acc: Dict[int, List[Any]] = {}
    for p in frame.get("players", []):
        gid = p.get("global_player_id")
        if gid is None or gid < 0 or p.get("x_m") is None:
            continue
        entry = acc.setdefault(int(gid), [0.0, 0.0, 0, p.get("team_id")])
        entry[0] += float(p["x_m"])
        entry[1] += float(p["y_m"])
        entry[2] += 1
    return {gid: (sx / n, sy / n, team) for gid, (sx, sy, n, team) in acc.items()}


def team_speed(
    before: Mapping[int, Tuple[float, float, Optional[str]]],
    after: Mapping[int, Tuple[float, float, Optional[str]]],
    seconds: float,
    min_players: int = 4,
) -> float:
    """Median speed (m/s) of the team players seen at both moments ``seconds`` apart; NaN with fewer than
    ``min_players``."""
    speeds = [
        math.hypot(after[g][0] - p[0], after[g][1] - p[1]) / seconds
        for g, p in before.items()
        if g in after and p[2] in TOUCH_TEAMS
    ]
    return float(np.median(speeds)) if len(speeds) >= min_players else float("nan")


def in_stoppage(activity: np.ndarray, frame: int, span: int, max_speed: float) -> bool:
    """Whether the team median speed over +- ``span`` frames is under ``max_speed`` (unknown speed: no)."""
    window = activity[max(0, frame - span) : frame + span + 1]
    return bool(np.isfinite(window).any() and np.nanmedian(window) < max_speed)


def frames_needed(peaks: Sequence[int], player_lag: int) -> Set[int]:
    needed: Set[int] = set()
    for i in peaks:
        needed.update((i - player_lag, i, i + player_lag))
    return needed


def candidate_rows(
    xy: np.ndarray,
    seen: np.ndarray,
    change: np.ndarray,
    peaks: Sequence[int],
    positions: Mapping[int, Mapping[str, Any]],
    model: TouchModel,
    fps: float,
    field_size_m: Tuple[float, float],
) -> List[Dict[str, Any]]:
    """One row per contact peak with a team player within reach: who, where, and the features (``FEATURES``)."""
    lag = _frames(model.lag_s, fps)
    seen_window = _frames(model.seen_window_s, fps)
    gap_cap = MAX_GAP_FEATURE_S * fps
    rows: List[Dict[str, Any]] = []
    for k, i in enumerate(peaks):
        players = {g: p for g, p in players_at(positions.get(i, {})).items() if p[2] in TOUCH_TEAMS}
        if not players or np.isnan(xy[i, 0]):
            continue
        bx, by = xy[i]
        ranked = sorted((math.hypot(p[0] - bx, p[1] - by), g, p) for g, p in players.items())
        d1, gid, (px, py, team) = ranked[0]
        if d1 > model.reach_m:
            continue
        d2 = ranked[1][0] if len(ranked) > 1 else 10.0
        before = (xy[i] - xy[i - lag]) * fps / lag if i >= lag else np.array([np.nan, np.nan])
        after = (xy[i + lag] - xy[i]) * fps / lag if i + lag < len(xy) else np.array([np.nan, np.nan])
        sb, sa = float(np.hypot(*before)), float(np.hypot(*after))
        angle = 0.0
        if sb > 0.5 and sa > 0.5:
            angle = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(before, after) / (sb * sa))))))
        lo, hi = max(0, i - seen_window), min(len(xy), i + seen_window + 1)
        prev_gap = i - peaks[k - 1] if k > 0 else 99 * fps
        next_gap = peaks[k + 1] - i if k + 1 < len(peaks) else 99 * fps
        p0, p1 = players_at(positions.get(i - lag, {})), players_at(positions.get(i + lag, {}))
        player_speed = (
            math.hypot(p1[gid][0] - p0[gid][0], p1[gid][1] - p0[gid][1]) * fps / (2 * lag)
            if gid in p0 and gid in p1
            else 0.0
        )
        edge = min(bx, field_size_m[0] - bx, by, field_size_m[1] - by)
        x = [
            math.log1p(change[i]),
            math.log1p(sb) if not math.isnan(sb) else 0.0,
            math.log1p(sa) if not math.isnan(sa) else 0.0,
            angle / 180.0,
            d1,
            min(d2 - d1, 5.0),
            sum(1 for d, _, _ in ranked if d <= CROWD_RADIUS_M),
            float(seen[lo:hi].mean()),
            float(seen[i]),
            min(prev_gap, gap_cap) / fps,
            min(next_gap, gap_cap) / fps,
            float(change[i] >= np.nanmax(change[lo:hi])),
            min(player_speed, 10.0),
            min(edge, 5.0),
        ]
        rows.append(
            {
                "frame": int(i),
                "player_id": int(gid),
                "team_id": team,
                "player_xy_m": [float(px), float(py)],
                "ball_xy_m": [float(bx), float(by)],
                "distance_m": float(d1),
                "velocity_change_mps": float(change[i]),
                "x": x,
            }
        )
    return rows


def decide(
    rows: Sequence[Dict[str, Any]], probability: np.ndarray, threshold: float, merge_frames: int, spell_frames: float
) -> List[Dict[str, Any]]:
    """Touches from scored candidates: over the threshold, the likeliest within ``merge_frames``, and the same
    player's next candidate within ``spell_frames`` dropped (a dribble is one spell)."""
    scored = sorted((r["frame"], float(p), r) for r, p in zip(rows, probability) if p >= threshold)
    kept: List[Tuple[float, Dict[str, Any]]] = []
    for frame, p, r in scored:
        if kept and frame - kept[-1][1]["frame"] <= merge_frames:
            if p > kept[-1][0]:
                kept[-1] = (p, r)
            continue
        kept.append((p, r))
    touches: List[Dict[str, Any]] = []
    for p, r in kept:
        if touches and touches[-1]["player_id"] == r["player_id"]:
            if r["frame"] - touches[-1]["aligned_frame_index"] < spell_frames:
                continue
        touches.append(
            {
                "aligned_frame_index": r["frame"],
                "player_id": r["player_id"],
                "team_id": r["team_id"],
                "ball_xy_m": r["ball_xy_m"],
                "player_xy_m": r["player_xy_m"],
                "distance_m": r["distance_m"],
                "velocity_change_mps": r["velocity_change_mps"],
                "probability": round(p, 4),
            }
        )
    return touches


def resolve_keeper_teams(
    touches: List[Dict[str, Any]], field_size_m: Tuple[float, float], fallback_window_frames: int
) -> None:
    """Keepers carry the role, not a team. A keeper is one person, whose team never changes: they take the team that
    most often plays the ball just before and after them (back-passes, throws and kicks out). A keeper with no such
    touch takes the votes at their goal within ``fallback_window_frames`` (teams switch ends at half-time, so a whole
    match of votes at one goal would mix both teams). Without a vote the role stays."""
    half = field_size_m[0] / 2.0
    by_player: Dict[int, Dict[str, int]] = {}
    at_goal: List[Tuple[int, str, str]] = []
    for i, t in enumerate(touches):
        if t["team_id"] != GOALKEEPER:
            continue
        side = "left" if t["player_xy_m"][0] < half else "right"
        for j in (i - 1, i + 1):
            if 0 <= j < len(touches) and touches[j]["team_id"] in (TEAM_A, TEAM_B):
                team = touches[j]["team_id"]
                votes = by_player.setdefault(int(t["player_id"]), {})
                votes[team] = votes.get(team, 0) + 1
                at_goal.append((int(t["aligned_frame_index"]), side, team))
    for t in touches:
        if t["team_id"] != GOALKEEPER:
            continue
        votes = by_player.get(int(t["player_id"]))
        if not votes:
            side = "left" if t["player_xy_m"][0] < half else "right"
            votes = {}
            for frame, goal, team in at_goal:
                if goal == side and abs(frame - int(t["aligned_frame_index"])) <= fallback_window_frames:
                    votes[team] = votes.get(team, 0) + 1
        if votes:
            t["team_id"] = max(votes, key=votes.get)
            t["keeper"] = True


def hold_possession(touches: List[Dict[str, Any]], n_frames: int, max_hold_frames: int) -> None:
    """Each touch holds the ball until the next touch (or the end), at most ``max_hold_frames``."""
    for a, b in zip(touches, touches[1:] + [None]):
        stop = b["aligned_frame_index"] if b else n_frames
        length = max(1, min(stop - a["aligned_frame_index"], max_hold_frames))
        a["segment_length_frames"] = int(length)
        a["segment_end_frame"] = int(a["aligned_frame_index"] + length - 1)


def detect_touches(
    ball_timeline: Sequence[Mapping[str, Any]],
    position_frames: Iterable[Mapping[str, Any]],
    n_frames: int,
    fps: float,
    field_size_m: Tuple[float, float],
    model: TouchModel,
) -> Dict[str, Any]:
    """Touch events for the whole match. ``position_frames`` are field-positions frames (``players`` with
    ``global_player_id``, ``x_m``, ``y_m``, ``team_id``, ``projection_quality``); they are read once, keeping only the
    frames around contact peaks."""
    xy, seen = ball_track(ball_timeline, n_frames, _frames(model.gap_fill_s, fps), _frames(model.smooth_s, fps))
    lag = _frames(model.lag_s, fps)
    change = velocity_change(xy, lag, fps)
    peaks = contact_frames(change, model.min_velocity_change_mps, _frames(model.peak_window_s, fps))
    needed = frames_needed(peaks, lag)
    positions: Dict[int, Dict[str, Any]] = {}
    # Team speed at every frame, from the frames lag before and after, while the frames stream past.
    gate = model.stoppage_span_s is not None and model.stoppage_max_team_speed_mps is not None
    activity = np.full(n_frames, np.nan)
    recent: Dict[int, Dict[int, Tuple[float, float, Optional[str]]]] = {}
    for frame in position_frames:
        index = int(frame.get("aligned_frame_index", -1))
        players = [
            p for p in frame.get("players", []) if str(p.get("projection_quality") or "exact") in POSITION_QUALITIES
        ]
        if index in needed:
            positions[index] = {"players": players}
        if gate or model.dead_ball is not None:
            recent[index] = players_at({"players": players})
            centre = index - lag
            before, after = recent.get(centre - lag), recent[index]
            if before and after and lag <= centre < n_frames - lag:
                activity[centre] = team_speed(before, after, 2 * lag / fps)
            for old in [f for f in recent if f < index - 2 * lag]:
                del recent[old]
    rows = candidate_rows(xy, seen, change, peaks, positions, model, fps, field_size_m)
    probability = model.probability(np.asarray([r["x"] for r in rows], dtype=np.float64)) if rows else np.zeros(0)
    stopped = 0
    if gate:
        span = _frames(model.stoppage_span_s, fps)
        for k, row in enumerate(rows):
            if in_stoppage(activity, row["frame"], span, model.stoppage_max_team_speed_mps):
                probability[k] = 0.0
                stopped += 1
    touches = decide(rows, probability, model.threshold, _frames(model.merge_s, fps), model.spell_s * fps)
    resolve_keeper_teams(touches, field_size_m, _frames(KEEPER_FALLBACK_WINDOW_S, fps))
    extra: Dict[str, Any] = {}
    if model.dead_ball is not None:
        # Marked, not removed: a dead-ball touch still holds the ball for possession, but is not counted.
        extra["dead_ball_touches"] = mark_dead_balls(
            touches, model.dead_ball, rows, activity, ball_timeline, n_frames, field_size_m, fps
        )
    hold_possession(touches, n_frames, _frames(model.max_hold_s, fps))
    return {
        "touch_events": touches,
        "contact_peaks": len(peaks),
        "candidates": len(rows),
        "candidates_in_stoppages": stopped,
        **extra,
        "model": {**touch_model_summary(model, fps), "candidates_in_stoppages": stopped, **extra},
    }


def touch_model_summary(model: TouchModel, fps: float) -> Dict[str, Any]:
    """What the report needs to know about the touches: which model, and what it was checked against."""
    validated_at_fps = model.validated_at(fps)

    def passes(stat: str) -> bool:
        return bool(validated_at_fps and (model.validation.get(stat) or {}).get("passes") is True)

    return {
        "detector": "classifier",
        "model": model.name,
        "fps": float(fps),
        "validated_fps": list(model.validated_fps),
        "validated_at_run_fps": validated_at_fps,
        # One flag per stat the report gates (post_game_report._metric_eligibility).
        "possession_share_validated": passes("possession_share"),
        "possession_edge_validated": passes("possession_edge"),
        "stoppage_rule": (
            {"span_s": model.stoppage_span_s, "max_team_speed_mps": model.stoppage_max_team_speed_mps}
            if model.stoppage_span_s is not None
            else None
        ),
        "possession_edge_even_band_pct": (model.validation.get("possession_edge") or {}).get("even_band_pct"),
        "touches_validated": passes("touches"),
        "passing_validated": passes("passing"),
        "tackles_validated": passes("tackles"),
        # Each team's totals have their own checks: a count can be right per team while it is wrong per player.
        # Team touches were checked with the dead-ball filter on (rule C), so its model holds their verdict.
        "team_touches_validated": (
            bool(validated_at_fps and (model.dead_ball.validation.get("team_touches") or {}).get("passes") is True)
            if model.dead_ball is not None
            else passes("team_touches")
        ),
        "team_passing_validated": passes("team_passing"),
        "team_tackles_validated": passes("team_tackles"),
        "possession_share_max_gap_points": (model.validation.get("possession_share") or {}).get("max_gap_points"),
        **({"dead_ball_filter": model.dead_ball.summary()} if model.dead_ball is not None else {}),
    }
