"""Touches from contact: the ball changes velocity next to a player (research prototype).

The pipeline's touches start whenever a player is the closest to the ball (``game_analytics``), so a ball rolling
past someone counts, often for an opponent. On QF-1's labelled windows that finds 59% of the real touches, 39% of
its touches are real and 64% go to the right team (``evaluate_touch_labels``). Here a touch is a sharp change in
the ball's velocity (direction or speed) with a player within reach at that moment, credited to the nearest
player; the same player's further contacts in one spell are dribbling, not new touches. Passes and possession
follow from consecutive touches as in the labels. Output is ``game_analytics``-shaped (``touch_events``,
``pass_events``) so ``evaluate_touch_labels`` can score it beside the run.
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
    gap_fill_frames: int = 6  # ball gaps up to this long are interpolated
    smooth_frames: int = 3  # moving average over the ball's position
    lag_frames: int = 5  # velocity before / after a frame over this many frames
    min_velocity_change_mps: float = 2.0  # |v_after - v_before|
    peak_window_frames: int = 6  # a contact is the largest change within +- this
    reach_m: float = 2.0  # nearest player must be this close to the ball
    # The same player touching again after this long is a new touch: receiving and then passing are two.
    new_spell_after_s: float = 0.25
    max_hold_s: float = 10.0


def ball_track(ball_frames: Sequence[Dict[str, Any]], start: int, end: int, settings: ContactSettings) -> np.ndarray:
    """(end - start, 2) ball positions in metres, NaN where unknown: detections, short gaps filled, smoothed."""
    n = end - start
    xy = np.full((n, 2), np.nan)
    for i in range(n):
        frame = ball_frames[start + i]
        if frame.get("ball_detected") and frame.get("ball_xy_m") is not None:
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
                out[i] = window.mean(axis=0)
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


def detect_touches(
    ball_frames: Sequence[Dict[str, Any]],
    position_frames: Dict[int, Dict[str, Any]],
    start: int,
    end: int,
    settings: ContactSettings,
) -> List[Dict[str, Any]]:
    xy = ball_track(ball_frames, start, end, settings)
    change = velocity_change(xy, settings.lag_frames)
    touches: List[Dict[str, Any]] = []
    for i in contact_frames(change, settings):
        frame = start + i
        players = players_at(position_frames.get(frame, {}))
        if not players:
            continue
        bx, by = xy[i]
        gid, (px, py, team) = min(players.items(), key=lambda kv: math.hypot(kv[1][0] - bx, kv[1][1] - by))
        distance = math.hypot(px - bx, py - by)
        if distance > settings.reach_m:
            continue
        last = touches[-1] if touches else None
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
            }
        )
    hold = int(settings.max_hold_s * FPS)
    for a, b in zip(touches, touches[1:] + [None]):
        stop = (b["aligned_frame_index"] if b else end) - 1
        a["segment_end_frame"] = min(stop, a["aligned_frame_index"] + hold)
        a["segment_length_frames"] = a["segment_end_frame"] - a["aligned_frame_index"] + 1
    return touches


def passes_from(touches: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Consecutive touches by different players: a pass if the teams match, else a turnover."""
    passes = []
    for a, b in zip(touches, touches[1:]):
        if a["player_id"] == b["player_id"]:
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
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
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
