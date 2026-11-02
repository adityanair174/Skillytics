"""Touches from contact: the ball changes velocity next to a player (research prototype).

The pipeline's touches start whenever a player is the closest to the ball (``game_analytics``), so a ball rolling
past someone counts, often for an opponent. On QF-1's labelled windows that finds 59% of the real touches, 39% of
its touches are real and 64% go to the right team (``evaluate_touch_labels``). Here a touch is a sharp change in
the ball's velocity (direction or speed) with a player within reach at that moment, credited to the nearest
player with a team or the keeper role; the same player's further contacts in one spell are dribbling, not new
touches. Each goal's keeper takes the team that plays the ball just before and after them. Passes and possession
follow from consecutive touches as in the labels. Dead-ball detection (line crossings, restarts from the laws'
places) is here but off: on QF-1's caged pitch it missed most stoppages. Output is ``game_analytics``-shaped
(``touch_events``, ``pass_events``) so ``evaluate_touch_labels`` can score it beside the run.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FPS = 30.0


@dataclass(frozen=True)
class ContactSettings:
    # Defaults tuned on QF-1 window w1 (03:00-08:00) only; w2 (16:00-21:00) is the unseen check.
    gap_fill_frames: int = 15  # ball gaps up to this long (half a second) are interpolated: it hides at feet
    smooth_frames: int = 3  # moving average over the ball's position
    # The fused timeline rejects real detections it judges too fast or clamped to a line (source
    # rejected_velocity / rejected_projection_clamp); they can be put back, with a median smooth for the jitter.
    use_rejected: bool = False
    smooth_median: bool = False
    lag_frames: int = 5  # velocity before / after a frame over this many frames
    min_velocity_change_mps: float = 2.0  # |v_after - v_before|
    peak_window_frames: int = 6  # a contact is the largest change within +- this
    reach_m: float = 2.0  # nearest player must be this close to the ball
    # The same player touching again after this long is a new touch: receiving and then passing are two.
    new_spell_after_s: float = 0.25
    max_hold_s: float = 10.0
    # Only players with a team or the keeper role can touch the ball: not referees, staff or unassigned fragments.
    credit_teamless: bool = False
    # Dead ball: play stops when the ball crosses a line (or goes unseen) and restarts with a kick from rest at
    # the place the laws give: the centre spot after a goal, the keeper's area after the goal line, the touchline
    # after a touchline, anywhere after the ball went unseen.
    # Off: on QF-1 neither line crossings nor the unseen ball found the stoppages (see the playbook).
    dead_ball: bool = False
    out_margin_m: float = 0.35  # the unclamped ball this far past a line is out of play
    out_frames: int = 2  # ... for this many detections in a row
    unseen_dead_s: float = 2.5  # the ball unseen this long (picked up, off the pitch) is dead
    rest_mps: float = 1.0  # a restart is a contact with the ball slower than this just before it
    rest_frames: int = 10  # ... over this many frames
    goal_half_width_m: float = 2.5  # across the goal line within this of the middle = a goal
    restart_line_m: float = 1.5  # kick-ins from within this of the touchline
    keeper_zone_m: float = 6.0  # goal kicks and keeper restarts from within this of the goal line
    centre_radius_m: float = 2.0  # kick-offs from within this of the centre spot


# Several triggers in one stoppage: the restart follows the strongest (a goal outranks the ball going out).
TRIGGER_RANK = {"unseen": 0, "touchline": 1, "goal_line": 2, "goal": 3}


def ball_track(ball_frames: Sequence[Dict[str, Any]], start: int, end: int, settings: ContactSettings) -> np.ndarray:
    """(end - start, 2) ball positions in metres, NaN where unknown: detections, short gaps filled, smoothed."""
    n = end - start
    xy = np.full((n, 2), np.nan)
    for i in range(n):
        frame = ball_frames[start + i]
        usable = bool(frame.get("ball_detected")) or (
            settings.use_rejected
            and str(frame.get("source", "")).startswith("rejected_")
            and frame.get("source_before_rejection") == "detection"
        )
        if usable and frame.get("ball_xy_m") is not None:
            xy[i] = frame["ball_xy_m"]
    known = ~np.isnan(xy[:, 0])
    idx = np.flatnonzero(known)
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= settings.gap_fill_frames + 1:
            t = np.linspace(0.0, 1.0, b - a + 1)[1:-1, None]
            xy[a + 1 : b] = xy[a] * (1 - t) + xy[b] * t
    k = settings.smooth_frames
    if k > 1:
        out = np.full_like(xy, np.nan)
        for i in range(n):
            window = xy[max(0, i - k // 2) : i + k // 2 + 1]
            if not np.isnan(window[:, 0]).any():
                out[i] = np.median(window, axis=0) if settings.smooth_median else window.mean(axis=0)
        xy = out
    return xy


def velocity_change(xy: np.ndarray, lag: int) -> np.ndarray:
    """|v_after - v_before| in m/s at each frame (NaN where either side is unknown)."""
    n = len(xy)
    change = np.full(n, np.nan)
    for i in range(lag, n - lag):
        before = (xy[i] - xy[i - lag]) * FPS / lag
        after = (xy[i + lag] - xy[i]) * FPS / lag
        change[i] = float(np.hypot(*(after - before)))
    return change


def contact_frames(change: np.ndarray, settings: ContactSettings) -> List[int]:
    """Indices where the change is over the threshold and the largest within +- peak_window_frames."""
    w = settings.peak_window_frames
    peaks: List[int] = []
    for i, value in enumerate(change):
        if not value >= settings.min_velocity_change_mps:
            continue
        window = change[max(0, i - w) : i + w + 1]
        if value >= np.nanmax(window) and not (peaks and i - peaks[-1] <= w):
            peaks.append(i)
    return peaks


def players_at(frame: Dict[str, Any]) -> Dict[int, Tuple[float, float, Optional[str]]]:
    """Each player's position (mean over cameras) and team at one frame of field_positions_timeline."""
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


def dead_ball_triggers(
    ball_frames: Sequence[Dict[str, Any]], start: int, end: int, settings: ContactSettings, field_m: Tuple[float, float]
) -> List[Tuple[int, str]]:
    """(window index, kind) where play stops: the unclamped ball ``out_margin_m`` past a line for ``out_frames``
    detections in a row (``goal``, ``goal_line`` or ``touchline``), or the start of ``unseen_dead_s`` without the
    ball (``unseen``)."""
    length, width = field_m
    unseen_frames = int(round(settings.unseen_dead_s * FPS))
    triggers: List[Tuple[int, str]] = []
    out_run = unseen = 0
    for i in range(end - start):
        frame = ball_frames[start + i]
        point = None
        if frame.get("ball_detected"):
            point = frame.get("ball_xy_m_unclamped") or frame.get("ball_xy_m")
        if point is None:
            unseen += 1
            out_run = 0
            if unseen == unseen_frames:
                triggers.append((i - unseen + 1, "unseen"))
            continue
        unseen = 0
        x, y = point
        past_goal_line = max(-x, x - length)
        past_touchline = max(-y, y - width)
        out_run = out_run + 1 if max(past_goal_line, past_touchline) >= settings.out_margin_m else 0
        if out_run == settings.out_frames:
            if past_goal_line < past_touchline:
                kind = "touchline"
            elif abs(y - width / 2.0) <= settings.goal_half_width_m:
                kind = "goal"
            else:
                kind = "goal_line"
            triggers.append((i - out_run + 1, kind))
    return triggers


def restart_spot_ok(kind: str, x: float, y: float, settings: ContactSettings, field_m: Tuple[float, float]) -> bool:
    """Whether a kick from (x, y) can restart play after a stoppage of this kind."""
    length, width = field_m
    if kind == "goal":
        return math.hypot(x - length / 2.0, y - width / 2.0) <= settings.centre_radius_m
    if kind == "goal_line":
        return min(x, length - x) <= settings.keeper_zone_m
    if kind == "touchline":
        return min(y, width - y) <= settings.restart_line_m
    return True


def detect_touches(
    ball_frames: Sequence[Dict[str, Any]],
    position_frames: Dict[int, Dict[str, Any]],
    start: int,
    end: int,
    settings: ContactSettings,
    field_m: Tuple[float, float] = (37.25, 27.75),
) -> List[Dict[str, Any]]:
    xy = ball_track(ball_frames, start, end, settings)
    change = velocity_change(xy, settings.lag_frames)
    speed = np.full(len(xy), np.nan)
    speed[1:] = np.hypot(*(xy[1:] - xy[:-1]).T) * FPS
    triggers = dead_ball_triggers(ball_frames, start, end, settings, field_m) if settings.dead_ball else []
    next_trigger = 0
    dead = False
    dead_kind = "unseen"
    touches: List[Dict[str, Any]] = []
    for i in contact_frames(change, settings):
        frame = start + i
        players = {
            gid: p
            for gid, p in players_at(position_frames.get(frame, {})).items()
            if settings.credit_teamless or p[2] in ("team_a", "team_b", "goalkeeper")
        }
        if not players:
            continue
        bx, by = xy[i]
        gid, (px, py, team) = min(players.items(), key=lambda kv: math.hypot(kv[1][0] - bx, kv[1][1] - by))
        distance = math.hypot(px - bx, py - by)
        if distance > settings.reach_m:
            continue
        restart = False
        while next_trigger < len(triggers) and triggers[next_trigger][0] <= i:
            index, kind = triggers[next_trigger]
            if not dead:
                if touches:
                    touches[-1]["dead_from"] = start + index
                dead_kind = kind
            elif TRIGGER_RANK[kind] > TRIGGER_RANK[dead_kind]:
                dead_kind = kind
            dead = True
            next_trigger += 1
        if dead:
            # Play is stopped until the ball is kicked from rest at the restart's place.
            before = speed[max(0, i - settings.rest_frames) : i]
            at_rest = np.any(~np.isnan(before)) and np.nanmedian(before) < settings.rest_mps
            if not (at_rest and restart_spot_ok(dead_kind, float(bx), float(by), settings, field_m)):
                continue
            dead = False
            restart = True
        last = None if restart or not touches else touches[-1]
        if last and last["player_id"] == gid and frame - last["aligned_frame_index"] < settings.new_spell_after_s * FPS:
            last["last_contact_frame"] = frame  # dribbling: the spell goes on
            continue
        touches.append(
            {
                "aligned_frame_index": frame,
                "player_id": gid,
                "team_id": team,
                "ball_xy_m": [float(bx), float(by)],
                "player_xy_m": [px, py],
                "distance_m": distance,
                "velocity_change_mps": float(change[i]),
                "last_contact_frame": frame,
                "restart": restart,
            }
        )
    hold = int(settings.max_hold_s * FPS)
    for a, b in zip(touches, touches[1:] + [None]):
        stop = min(b["aligned_frame_index"] if b else end, a.get("dead_from", end)) - 1
        a["segment_end_frame"] = max(a["aligned_frame_index"], min(stop, a["aligned_frame_index"] + hold))
        a["segment_length_frames"] = a["segment_end_frame"] - a["aligned_frame_index"] + 1
    resolve_keeper_teams(touches, field_m)
    return touches


def resolve_keeper_teams(touches: List[Dict[str, Any]], field_m: Tuple[float, float]) -> None:
    """Keepers carry the role, not a team. Each goal's keeper takes the team that most often plays the ball just
    before and after them (back-passes, throws and kicks out); without a vote the role stays."""
    half = field_m[0] / 2.0
    votes: Dict[str, Dict[str, int]] = {"left": {}, "right": {}}
    for i, t in enumerate(touches):
        if t["team_id"] != "goalkeeper":
            continue
        side = "left" if t["player_xy_m"][0] < half else "right"
        for j in (i - 1, i + 1):
            if 0 <= j < len(touches) and touches[j]["team_id"] in ("team_a", "team_b"):
                team = touches[j]["team_id"]
                votes[side][team] = votes[side].get(team, 0) + 1
    for t in touches:
        if t["team_id"] == "goalkeeper":
            side = votes["left" if t["player_xy_m"][0] < half else "right"]
            if side:
                t["team_id"] = max(side, key=side.get)
                t["keeper"] = True


def passes_from(touches: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Consecutive touches by different players: a pass if the teams match, else a turnover. A restart after a
    dead ball begins a new move, as a stoppage does in the labels."""
    passes = []
    for a, b in zip(touches, touches[1:]):
        if a["player_id"] == b["player_id"] or b.get("restart"):
            continue
        known = a["team_id"] in ("team_a", "team_b") and b["team_id"] in ("team_a", "team_b")
        passes.append(
            {
                "from_frame": a["aligned_frame_index"],
                "to_frame": b["aligned_frame_index"],
                "from_player": a["player_id"],
                "to_player": b["player_id"],
                "from_team": a["team_id"] if known else None,
                "to_team": b["team_id"] if known else None,
                "success": bool(known and a["team_id"] == b["team_id"]),
            }
        )
    return passes


def load_positions(path: Path, ranges: Sequence[Tuple[int, int]]) -> Dict[int, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    keep: Dict[int, Dict[str, Any]] = {}
    for frame in frames:
        index = int(frame["aligned_frame_index"])
        if any(a <= index < b for a, b in ranges):
            keep[index] = frame
    return keep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect touches from ball contact for frame ranges of a run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--range", action="append", required=True, help="START-END aligned frames; repeat.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Writes game_analytics.json here.")
    for name, value in asdict(ContactSettings()).items():
        kind = (lambda text: text.lower() in ("1", "true", "yes")) if isinstance(value, bool) else type(value)
        parser.add_argument("--" + name.replace("_", "-"), type=kind, default=value)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    settings = ContactSettings(**{k: getattr(args, k) for k in asdict(ContactSettings())})
    ranges = [tuple(int(x) for x in r.split("-")) for r in args.range]
    with (args.run_dir / "ball_timeline.json").open("r", encoding="utf-8") as f:
        ball = json.load(f)
    positions = load_positions(args.run_dir / "field_positions_timeline.json", ranges)
    touches: List[Dict[str, Any]] = []
    passes: List[Dict[str, Any]] = []
    for start, end in ranges:
        found = detect_touches(ball, positions, start, end, settings)
        touches += found
        passes += passes_from(found)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "contact_touches",
        "settings": asdict(settings),
        "touch_events": touches,
        "pass_events": passes,
    }
    (args.out_dir / "game_analytics.json").write_text(json.dumps(payload), encoding="utf-8")
    print(f"touches={len(touches)} passes={len(passes)} -> {args.out_dir / 'game_analytics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
