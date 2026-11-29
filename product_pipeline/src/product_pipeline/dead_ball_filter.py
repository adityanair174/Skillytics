"""Which touches happen while the ball is dead: judged touch by touch, then together with the touches around them.

The touch stage (``touch_detection.detect_touches``) finds contacts with a player; a fifth of them happen while play
is stopped (the ball fetched, carried, knocked back for a restart) and none is a touch in a labeller's count. Each
decided touch gets the dead-ball log-odds of a logistic model over ``FEATURES`` (positive evidence: time since the ball
was last seen leaving the pitch and how far, the ball's and the player's speed, the teams' speed against the match's,
distance to a line, contacts nearby, the two cameras' disagreement on the ball, the previous touch), averaged with the
touches within ``span_s`` (a dead ball lasts from the stoppage to the restart, so its touches come in runs; the
touch's own score counts ``own_weight`` times). Touches over ``threshold`` are marked ``dead_ball``; they still hold
the ball for possession, but are not counted as touches, passes or tackles (``game_analytics``).

Rule C of the ball-stats benchmark (``docs/agent-playbooks/ball-events-benchmark-v1.md``, rounds 19, 24 and 28): with
it every team's touch count was within 20% on all five labelled windows of QF-1 and QF-2. The model and its threshold
live in ``configs/dead_ball_filter.v1.json`` (``research/train_dead_ball_filter``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEAD_BALL_MODEL_SCHEMA = "dead_ball_filter/1"
FEATURES = (
    "since_out_s",
    "out_depth_m",
    "ball_speed_before",
    "ball_speed_after",
    "team_rel_3s",
    "team_rel_8s",
    "edge_m",
    "candidates_3s",
    "camera_disagreement_m",
    "same_player_as_previous",
    "gap_to_previous_s",
    "player_speed",
)
OUT_MARGIN_M = 0.3
OUT_FRAMES = 3
PROBABILITY_CLIP = 1e-4


@dataclass(frozen=True)
class DeadBallModel:
    name: str
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray  # intercept, then one weight per standardised feature
    span_s: float
    own_weight: float
    threshold: float  # on the neighbour-averaged log-odds
    validation: Mapping[str, Any]

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        """Each row's dead-ball log-odds (from a probability clipped to [1e-4, 1 - 1e-4])."""
        Z = np.hstack([np.ones((len(X), 1)), (np.asarray(X, dtype=np.float64) - self.mean) / self.std])
        # macOS Accelerate raises spurious floating-point flags inside matmuls (as touch_detection notes); the
        # features are finite and the probability is clipped below.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            p = 1.0 / (1.0 + np.exp(-Z @ self.weights))
        p = np.clip(p, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
        return np.log(p / (1.0 - p))

    def scores(self, X: np.ndarray, frames: Sequence[int], fps: float) -> np.ndarray:
        """Each touch's log-odds averaged with its neighbours' (``neighbour_average``)."""
        span = int(round(self.span_s * fps))
        return neighbour_average(self.log_odds(X), np.asarray(frames, dtype=np.int64), span, self.own_weight)

    def summary(self) -> Dict[str, Any]:
        return {"model": self.name, "span_s": self.span_s, "own_weight": self.own_weight, "threshold": self.threshold}


def load_dead_ball_model(path: Path) -> DeadBallModel:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != DEAD_BALL_MODEL_SCHEMA:
        raise ValueError(f"{path}: schema must be {DEAD_BALL_MODEL_SCHEMA}")
    if list(payload["features"]) != list(FEATURES):
        raise ValueError(f"{path}: features differ from dead_ball_filter.FEATURES")
    return DeadBallModel(
        name=str(payload["name"]),
        mean=np.asarray(payload["standardise"]["mean"], dtype=np.float64),
        std=np.asarray(payload["standardise"]["std"], dtype=np.float64),
        weights=np.asarray(payload["weights"], dtype=np.float64),
        span_s=float(payload["neighbours"]["span_s"]),
        own_weight=float(payload["neighbours"]["own_weight"]),
        threshold=float(payload["threshold_log_odds"]),
        validation=dict(payload.get("validation") or {}),
    )


def neighbour_average(score: np.ndarray, frames: np.ndarray, span_frames: int, own_weight: float) -> np.ndarray:
    """Each score averaged with the scores of the other touches within ``span_frames``; its own counts
    ``own_weight`` times."""
    out = np.asarray(score, dtype=float).copy()
    for i in range(len(out)):
        near = np.flatnonzero(np.abs(frames - frames[i]) <= span_frames)
        near = near[near != i]
        if len(near):
            out[i] = (own_weight * score[i] + score[near].sum()) / (own_weight + len(near))
    return out


def raw_ball_positions(ball_timeline: Sequence[Mapping[str, Any]], n: int) -> np.ndarray:
    """(n, 2) where the fused ball projected before any clamping to the pitch (NaN where unknown)."""
    raw = np.full((n, 2), np.nan, dtype=np.float32)
    for row in ball_timeline:
        i = int(row.get("aligned_frame_index", -1))
        xy = row.get("ball_xy_m_unclamped") or row.get("ball_xy_m")
        if 0 <= i < n and xy is not None:
            raw[i] = xy
    return raw


def camera_ball_positions(ball_timeline: Sequence[Mapping[str, Any]]) -> Dict[int, Mapping[str, Sequence[float]]]:
    """Each frame's per-camera ball positions on the ground, where both cameras have one."""
    return {
        int(row["aligned_frame_index"]): row["camera_xy_m"]
        for row in ball_timeline
        if row.get("camera_xy_m") and len(row["camera_xy_m"]) == 2
    }


def ball_outs(raw_xy: np.ndarray, field_size: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Frames where the ball was seen leaving the pitch (over ``OUT_MARGIN_M`` outside for ``OUT_FRAMES`` frames), and
    each frame's distance inside the nearest line (negative: outside; +inf: unknown)."""
    length, width = field_size
    known = np.isfinite(raw_xy[:, 0])
    margin = np.full(len(raw_xy), np.inf)
    margin[known] = np.minimum.reduce(
        [raw_xy[known, 0], length - raw_xy[known, 0], raw_xy[known, 1], width - raw_xy[known, 1]]
    )
    outs, run = [], 0
    for i, outside in enumerate(margin < -OUT_MARGIN_M):
        run = run + 1 if outside else 0
        if run == OUT_FRAMES:
            outs.append(i - OUT_FRAMES + 1)
    return np.asarray(outs, dtype=np.int64), margin


def dead_ball_features(
    touches: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    activity: np.ndarray,
    raw_xy: np.ndarray,
    camera_xy: Mapping[int, Mapping[str, Sequence[float]]],
    field_size: Tuple[float, float],
    fps: float,
) -> np.ndarray:
    """One row of ``FEATURES`` per touch (touches in time order). ``activity`` is the teams' median speed at each
    frame (``touch_detection.team_speed``), ``candidate_rows`` the touch stage's contact candidates (``frame``, ``x``)."""
    outs, margin = ball_outs(raw_xy, field_size)
    match_speed = float(np.nanmedian(activity)) if np.isfinite(activity).any() else 1.0
    candidate_frames = np.asarray([row["frame"] for row in candidate_rows], dtype=np.int64)
    row_of = {row["frame"]: row for row in candidate_rows}
    span3, span8 = int(round(3 * fps)), int(round(8 * fps))
    rows: List[List[float]] = []
    previous: Optional[Mapping[str, Any]] = None
    for touch in touches:
        f = int(touch["aligned_frame_index"])
        before = outs[outs <= f]
        since = (f - before[-1]) / fps if len(before) else 60.0
        depth = float(-np.min(margin[before[-1] : before[-1] + 15])) if len(before) else 0.0
        x = (row_of.get(f) or {}).get("x") or [0.0] * 14
        w3, w8 = activity[max(0, f - span3) : f + span3 + 1], activity[max(0, f - span8) : f + span8 + 1]
        cams = camera_xy.get(f) or {}
        disagreement = (
            float(np.hypot(*(np.asarray(cams["left"]) - np.asarray(cams["right"]))))
            if "left" in cams and "right" in cams
            else -1.0
        )
        rows.append(
            [
                min(since, 60.0),
                min(depth, 10.0),
                float(x[1]),
                float(x[2]),
                float(np.nanmedian(w3)) / match_speed if np.isfinite(w3).any() else 1.0,
                float(np.nanmedian(w8)) / match_speed if np.isfinite(w8).any() else 1.0,
                float(min(max(margin[f], -2.0), 10.0)) if np.isfinite(margin[f]) else 5.0,
                float(((candidate_frames >= f - span3) & (candidate_frames <= f + span3)).sum()),
                min(disagreement, 10.0),
                1.0 if previous is not None and previous["player_id"] == touch["player_id"] else 0.0,
                min((f - int(previous["aligned_frame_index"])) / fps, 10.0) if previous is not None else 10.0,
                float(x[12]),
            ]
        )
        previous = touch
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FEATURES))


def mark_dead_balls(
    touches: List[Dict[str, Any]],
    model: DeadBallModel,
    candidate_rows: Sequence[Mapping[str, Any]],
    activity: np.ndarray,
    ball_timeline: Sequence[Mapping[str, Any]],
    n_frames: int,
    field_size: Tuple[float, float],
    fps: float,
) -> int:
    """Mark each touch ``dead_ball`` (and its ``dead_ball_score``) in place; returns how many are dead."""
    if not touches:
        return 0
    X = dead_ball_features(
        touches,
        candidate_rows,
        activity,
        raw_ball_positions(ball_timeline, n_frames),
        camera_ball_positions(ball_timeline),
        field_size,
        fps,
    )
    scores = model.scores(X, [int(t["aligned_frame_index"]) for t in touches], fps)
    for touch, score in zip(touches, scores):
        touch["dead_ball"] = bool(score > model.threshold)
        touch["dead_ball_score"] = round(float(score), 4)
    return int(sum(1 for t in touches if t["dead_ball"]))


def counted(touch_events: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """The touches that count as touches (and make passes and tackles): not marked ``dead_ball``."""
    return [t for t in touch_events if not t.get("dead_ball")]
