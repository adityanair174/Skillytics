"""Which kept touches are dead-ball extras: a per-touch classifier from positive evidence, tested across windows.

44% of the run's extra touches fall in labelled dead balls: the ball fetched, carried, set on a spot, a keeper's goal
kick being set up (benchmark playbook round 18). A per-second live/dead state did not transfer between QF-1 and
QF-2, because it leaned on "ball not seen", and QF-2's ball goes unseen while a camera is stuck on a spare ball.
This judges each kept touch instead, from what was seen:

- time since the ball was last seen leaving the pitch (raw projection over 0.3 m outside for 3 frames) and how far;
- the ball's speed before and after the touch, and the touching player's speed;
- the team players' median speed over +-3 s and +-8 s, relative to the match's median;
- the ball's distance to the nearest line;
- contact candidates within +-3 s;
- the two cameras' disagreement on where the ball is (a ball in the air or in hands projects apart);
- whether the previous kept touch was the same player, and how long ago.

Labels: a kept touch matched to a labelled touch is real; an unmatched one inside a labelled dead ball (stoppage mark
to the next labelled touch) is a dead-ball extra. Logistic regression (numpy, L2), standardised features.
``leave_one_window_out`` trains on the other windows and sets the threshold on them (a share of their real touches
lost), then drops the held-out window's touches over it.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.dead_ball_touches \\
      --cache-dir <touch_harness caches> --run qf1_heldout_validated:qf1_touches_v1 \\
      --run qf2_auto_teams:qf2_touches_v1,qf2_touches_v2,qf2_touches_v3 --timeline-root output/aws_pilot
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..touch_detection import load_touch_model, team_speed
from .evaluate_touch_labels import match_in_time
from .touch_harness import finish_touches, headline, players_in_frame, production_touches, score_windows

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


def ball_outs(cache: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Frames where the ball was seen leaving the pitch, and each frame's distance inside the nearest line (negative:
    outside; +inf: unknown)."""
    length, width = cache["field_size"]
    raw = cache["raw_xy"]
    known = np.isfinite(raw[:, 0])
    margin = np.full(cache["n"], np.inf)
    margin[known] = np.minimum.reduce([raw[known, 0], length - raw[known, 0], raw[known, 1], width - raw[known, 1]])
    outs, run = [], 0
    for i, outside in enumerate(margin < -OUT_MARGIN_M):
        run = run + 1 if outside else 0
        if run == OUT_FRAMES:
            outs.append(i - OUT_FRAMES + 1)
    return np.asarray(outs, dtype=np.int64), margin


def team_activity(cache: Mapping[str, Any]) -> np.ndarray:
    n, lag, fps = cache["n"], cache["lag"], cache["fps"]
    activity = np.full(n, np.nan)
    for i in range(lag, n - lag):
        before, after = players_in_frame(cache, i - lag), players_in_frame(cache, i + lag)
        if before and after:
            activity[i] = team_speed(before, after, 2 * lag / fps)
    return activity


def touch_features(
    cache: Mapping[str, Any],
    touches: Sequence[Mapping[str, Any]],
    camera_xy: Mapping[int, Mapping[str, Sequence[float]]],
    activity: Optional[np.ndarray] = None,
) -> np.ndarray:
    """One row of ``FEATURES`` per touch (touches in time order)."""
    fps = cache["fps"]
    outs, margin = ball_outs(cache)
    activity = team_activity(cache) if activity is None else activity
    match_speed = float(np.nanmedian(activity))
    candidate_frames = np.asarray([row["frame"] for row in cache["rows"]], dtype=np.int64)
    row_of = {row["frame"]: row for row in cache["rows"]}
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


def camera_positions(timeline_path: Path) -> Dict[int, Dict[str, Sequence[float]]]:
    with timeline_path.open("r", encoding="utf-8") as f:
        return {
            int(row["aligned_frame_index"]): row["camera_xy_m"]
            for row in json.load(f)
            if row.get("camera_xy_m") and len(row["camera_xy_m"]) == 2
        }


def label_touches(
    touches: Sequence[Mapping[str, Any]], label_cache: Mapping[str, Any], tolerance: int = 15
) -> List[Tuple[str, str, int]]:
    """(window, label, frame) for the run's touches inside labelled windows: real, dead (an extra inside a labelled
    dead ball) or other (another extra)."""
    out: List[Tuple[str, str, int]] = []
    events = sorted(label_cache["labels"]["events"], key=lambda e: e["aligned_frame"])
    for window in label_cache["pack"]["windows"]:
        if window["id"] not in label_cache["windows"]:
            continue
        a, b = int(window["start_aligned"]), int(window["end_aligned"])
        own = [e for e in events if e["window"] == window["id"]]
        dead_spans = []
        for e in own:
            if e["kind"] == "stoppage":
                nxt = [
                    x["aligned_frame"] for x in own if x["kind"] == "touch" and x["aligned_frame"] > e["aligned_frame"]
                ]
                dead_spans.append((e["aligned_frame"], nxt[0] if nxt else b))
        gt = sorted(e["aligned_frame"] for e in own if e["kind"] == "touch")
        run = [t for t in touches if a <= int(t["aligned_frame_index"]) < b]
        matched = {j for _, j in match_in_time(gt, [int(t["aligned_frame_index"]) for t in run], tolerance)}
        name = f"{Path(label_cache['pack_dir']).name}:{window['id']}"
        for j, t in enumerate(run):
            f = int(t["aligned_frame_index"])
            kind = "real" if j in matched else ("dead" if any(s <= f < e for s, e in dead_spans) else "other")
            out.append((name, kind, f))
    return out


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 60) -> Dict[str, np.ndarray]:
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / std])
    w = np.zeros(Z.shape[1])
    for _ in range(steps):
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(-Z @ w))
        grad = Z.T @ (p - y) + l2 * np.r_[0.0, w[1:]]
        hess = (Z.T * (p * (1 - p))) @ Z + l2 * np.diag(np.r_[0.0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(hess, grad)
    return {"mean": mean, "std": std, "weights": w}


def predict(model: Mapping[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    Z = np.hstack([np.ones((len(X), 1)), (X - model["mean"]) / model["std"]])
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-Z @ model["weights"]))


def leave_one_window_out(
    X: np.ndarray, labels: np.ndarray, windows: np.ndarray, real_loss: float
) -> Tuple[np.ndarray, Dict[str, Dict[str, int]]]:
    """Which touches each held-out window drops: trained on the other windows (real against dead), with the
    threshold that loses ``real_loss`` of their real touches."""
    drop = np.zeros(len(X), dtype=bool)
    tally: Dict[str, Dict[str, int]] = {}
    for window in sorted(set(windows)):
        train = (windows != window) & ((labels == "real") | (labels == "dead"))
        model = fit(X[train], (labels[train] == "dead").astype(float))
        threshold = float(np.quantile(predict(model, X[(windows != window) & (labels == "real")]), 1 - real_loss))
        test = windows == window
        drop[test] = predict(model, X[test]) > threshold
        tally[window] = {kind: int((drop & test & (labels == kind)).sum()) for kind in ("real", "dead", "other")} | {
            f"{kind}_total": int((test & (labels == kind)).sum()) for kind in ("real", "dead")
        }
    return drop, tally


def neighbour_average(
    score: np.ndarray, windows: np.ndarray, frames: np.ndarray, span_frames: int, own_weight: float
) -> np.ndarray:
    """Each touch's score averaged with the scores of its window's other touches within ``span_frames``; its own
    counts ``own_weight`` times. A dead ball lasts from the stoppage to the restart, so its touches come in runs."""
    out = np.asarray(score, dtype=float).copy()
    for window in set(windows.tolist()):
        idx = np.flatnonzero(windows == window)
        f = frames[idx]
        for k, i in enumerate(idx):
            near = idx[(np.abs(f - f[k]) <= span_frames) & (idx != i)]
            if len(near):
                out[i] = (own_weight * score[i] + score[near].sum()) / (own_weight + len(near))
    return out


def leave_one_window_out_smoothed(
    X: np.ndarray,
    labels: np.ndarray,
    windows: np.ndarray,
    frames: np.ndarray,
    real_loss: float,
    span_frames: int,
    own_weight: float,
) -> Tuple[np.ndarray, Dict[str, Dict[str, int]]]:
    """``leave_one_window_out`` on each touch's log-odds averaged with its neighbours' (``neighbour_average``): the
    model that never saw the held-out window scores every touch, and the threshold loses ``real_loss`` of the other
    windows' real touches. On the still-lock runs (28 Nov 2026) a 5 s span caught 44-73% of dead-ball extras where the
    per-touch filter caught 35-63%, for no more real touches lost (playbook round 24)."""
    drop = np.zeros(len(X), dtype=bool)
    tally: Dict[str, Dict[str, int]] = {}
    for window in sorted(set(windows)):
        train = (windows != window) & ((labels == "real") | (labels == "dead"))
        model = fit(X[train], (labels[train] == "dead").astype(float))
        p = np.clip(predict(model, X), 1e-4, 1 - 1e-4)
        score = neighbour_average(np.log(p / (1 - p)), windows, frames, span_frames, own_weight)
        threshold = float(np.quantile(score[(windows != window) & (labels == "real")], 1 - real_loss))
        test = windows == window
        drop[test] = score[test] > threshold
        tally[window] = {kind: int((drop & test & (labels == kind)).sum()) for kind in ("real", "dead", "other")} | {
            f"{kind}_total": int((test & (labels == kind)).sum()) for kind in ("real", "dead")
        }
    return drop, tally


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Leave-one-window-out test of the dead-ball touch classifier.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="touch_harness caches.")
    parser.add_argument("--run", action="append", required=True, help="RUN_NAME:PACK[,PACK...]")
    parser.add_argument("--timeline-root", type=Path, required=True, help="Folder holding RUN_NAME/ball_timeline.json")
    parser.add_argument("--real-loss", type=float, default=0.02)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    model = load_touch_model()
    runs: Dict[str, Any] = {}
    X_all, labels, windows, frames, owners = [], [], [], [], []
    for spec in args.run:
        name, packs = spec.split(":", 1)
        with (args.cache_dir / f"run_{name}.pkl").open("rb") as f:
            cache = pickle.load(f)
        label_caches = []
        for pack in packs.split(","):
            with (args.cache_dir / f"labels_{name}_{pack}.pkl").open("rb") as f:
                label_caches.append(pickle.load(f))
        touches = production_touches(cache, model)["touch_events"]
        X = touch_features(cache, touches, camera_positions(args.timeline_root / name / "ball_timeline.json"))
        index = {int(t["aligned_frame_index"]): k for k, t in enumerate(touches)}
        for lc in label_caches:
            for window, kind, frame in label_touches(touches, lc):
                X_all.append(X[index[frame]])
                labels.append(kind)
                windows.append(window)
                frames.append(frame)
                owners.append(name)
        runs[name] = {"cache": cache, "labels": label_caches, "touches": touches}
    drop, tally = leave_one_window_out(np.asarray(X_all), np.asarray(labels), np.asarray(windows), args.real_loss)
    result: Dict[str, Any] = {"real_loss": args.real_loss, "windows": {}}
    for name, run in runs.items():
        dropped = {frames[i] for i in range(len(frames)) if drop[i] and owners[i] == name}
        kept = [dict(t) for t in run["touches"] if int(t["aligned_frame_index"]) not in dropped]
        for t in kept:
            t.pop("segment_length_frames", None)
            t.pop("segment_end_frame", None)
        scores = score_windows(
            run["cache"], run["labels"], finish_touches(run["cache"], kept, model), args.cache_dir / f"scratch_{name}"
        )
        for key, score in scores.items():
            result["windows"][key] = {"dropped": tally.get(key), "after": headline(score)}
            h, d = headline(score), tally.get(key) or {}
            print(
                f"{key:20} dead {d.get('dead')}/{d.get('dead_total')} real lost {d.get('real')}/{d.get('real_total')}"
                f" | touches {h['touch_count_error']:+.2f} found {h['found']:.2f} real {h['real']:.2f}"
                f" passes {h['pass_count_error']:+.2f} completion gap {h['completion_gap']}"
            )
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
