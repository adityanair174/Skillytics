"""Learned touches: a logistic regression over contact candidates, trained on one match, tested on another.

``contact_touches`` keeps a contact by fixed rules (velocity change, reach, spells). Here a generous version of
it proposes candidates, each is described by 14 features (how sharply and how fast the ball changes, how near
the nearest player is and how alone, whether the ball was being tracked, the gaps to neighbouring candidates,
the player's speed, the distance to a line), and a regularised logistic regression (numpy, no new dependency)
learns which candidates are touches from person-labelled touch packs (``serve_touch_labeler``). The threshold is
chosen by swapping the training match's two windows, never on the test match. Kept candidates go through time
suppression, the same-player spell rule and keeper teams as in ``contact_touches``.

    python -m product_pipeline.research.touch_classifier --cache-dir <scratch> [--root <checkout>] [--out-json r.json]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import contact_touches as ct
from .evaluate_touch_labels import labelled_passes, match_in_time

ROOT = Path(__file__).resolve().parents[4]
# name: (run dir, touch pack dir, window id, first aligned frame, end aligned frame)
SETS = {
    "qf1_w1": (
        "output/aws_pilot/qf1_heldout_validated",
        "data_output/ball_events_gt/qf1_touches_v1",
        "w1",
        5400,
        14400,
    ),
    "qf1_w2": (
        "output/aws_pilot/qf1_heldout_validated",
        "data_output/ball_events_gt/qf1_touches_v1",
        "w2",
        28800,
        37800,
    ),
    "qf2_w1": ("output/aws_pilot/qf2_auto_teams", "data_output/ball_events_gt/qf2_touches_v1", "w1", 9000, 18000),
    # QF-2 15:00-20:00, second half. Round 6 dropped a feature after seeing qf2_w1, so this is the clean test.
    "qf2_w2": ("output/aws_pilot/qf2_auto_teams", "data_output/ball_events_gt/qf2_touches_v2", "w1", 27000, 36000),
    # QF-2 00:00-05:00, first half. Built 2026-11-02 as the clean test for the next touch-layer change (round 12).
    "qf2_w0": ("output/aws_pilot/qf2_auto_teams", "data_output/ball_events_gt/qf2_touches_v3", "w1", 0, 9000),
}
TRAIN = ("qf1_w1", "qf1_w2")
TEST = ("qf2_w1", "qf2_w2", "qf2_w0")
FEATURES = [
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
]
# Generous candidates: a lower velocity change, a shorter peak window and a longer reach than contact_touches.
GENEROUS = replace(ct.ContactSettings(), min_velocity_change_mps=1.0, peak_window_frames=3, reach_m=3.0)
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
# Candidates closer than this are one contact (decide). 12, not 8: on QF-1 (w1 <-> w2 swap) a second touch within
# 0.5 s of a matched one was 30% of the false touches, and 12 scored better than 8 with every feature set tried.
# F1 0.697 -> 0.716 on QF-2 05:00-10:00, 0.691 -> 0.732 on the untouched 15:00-20:00 (benchmark playbook,
# rounds 6-7); passes found fall there (33% -> 26%) with touches found (73% -> 69%).
NMS_FRAMES = 12


def candidates(
    ball: Sequence[Dict[str, Any]], pos: Dict[int, Dict[str, Any]], start: int, end: int, field_m=(37.25, 27.75)
) -> List[Dict[str, Any]]:
    """Generous contact candidates with their features (``x``, in ``FEATURES`` order)."""
    s = GENEROUS
    xy = ct.ball_track(ball, start, end, s)
    change = ct.velocity_change(xy, s.lag_frames)
    seen = np.array([bool(ball[start + i].get("ball_detected")) for i in range(end - start)])
    peaks = ct.contact_frames(change, s)
    rows: List[Dict[str, Any]] = []
    for k, i in enumerate(peaks):
        players = {
            g: p for g, p in ct.players_at(pos.get(start + i, {})).items() if p[2] in ("team_a", "team_b", "goalkeeper")
        }
        if not players or np.isnan(xy[i, 0]):
            continue
        bx, by = xy[i]
        ranked = sorted((math.hypot(p[0] - bx, p[1] - by), g, p) for g, p in players.items())
        d1, gid, (px, py, team) = ranked[0]
        if d1 > s.reach_m:
            continue
        d2 = ranked[1][0] if len(ranked) > 1 else 10.0
        lag = s.lag_frames
        before = (xy[i] - xy[i - lag]) * ct.FPS / lag if i >= lag else np.array([np.nan, np.nan])
        after = (xy[i + lag] - xy[i]) * ct.FPS / lag if i + lag < len(xy) else np.array([np.nan, np.nan])
        sb, sa = float(np.hypot(*before)), float(np.hypot(*after))
        angle = 0.0
        if sb > 0.5 and sa > 0.5:
            angle = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(before, after) / (sb * sa))))))
        lo, hi = max(0, i - 15), min(len(xy), i + 16)
        prev_gap = i - peaks[k - 1] if k > 0 else 99
        next_gap = peaks[k + 1] - i if k + 1 < len(peaks) else 99
        p0, p1 = ct.players_at(pos.get(start + i - 5, {})), ct.players_at(pos.get(start + i + 5, {}))
        pspeed = math.hypot(p1[gid][0] - p0[gid][0], p1[gid][1] - p0[gid][1]) * 3 if gid in p0 and gid in p1 else 0.0
        edge = min(bx, field_m[0] - bx, by, field_m[1] - by)
        x = [
            math.log1p(change[i]),
            math.log1p(sb) if not math.isnan(sb) else 0.0,
            math.log1p(sa) if not math.isnan(sa) else 0.0,
            angle / 180.0,
            d1,
            min(d2 - d1, 5.0),
            sum(1 for d, _, _ in ranked if d <= 2.0),
            float(seen[lo:hi].mean()),
            float(seen[i]),
            min(prev_gap, 60) / 30.0,
            min(next_gap, 60) / 30.0,
            float(change[i] >= np.nanmax(change[lo:hi])),
            min(pspeed, 10.0),
            min(edge, 5.0),
        ]
        rows.append(
            {
                "frame": start + i,
                "player_id": gid,
                "team_id": team,
                "player_xy_m": [px, py],
                "ball_xy_m": [float(bx), float(by)],
                "x": x,
            }
        )
    return rows


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> Tuple[Callable, np.ndarray]:
    """L2-regularised logistic regression by Newton steps on standardised features (intercept unpenalised)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9

    def design(Xn: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(Xn), 1)), (Xn - mu) / sd])

    Z = design(X)
    w = np.zeros(Z.shape[1])
    penalty = np.diag(np.full(len(w), l2))
    penalty[0, 0] = 0.0
    # macOS Accelerate raises spurious divide/overflow warnings inside matmul; the results are checked instead.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(Z @ w)))
            gradient = Z.T @ (p - y) + penalty @ w
            hessian = Z.T @ (Z * (p * (1 - p))[:, None]) + penalty
            w = w - np.linalg.solve(hessian, gradient)
    if not np.isfinite(w).all():
        raise ValueError("logistic regression did not converge to finite weights")

    def predict(Xn: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return 1.0 / (1.0 + np.exp(-(design(Xn) @ w)))

    return predict, w


def decide(
    rows: Sequence[Dict[str, Any]],
    prob: np.ndarray,
    threshold: float,
    nms_frames: int = NMS_FRAMES,
    spell_s: float = 0.25,
) -> List[Dict[str, Any]]:
    """Touches from scored candidates: over the threshold, the most likely within ``nms_frames``, the same
    player's next candidate within ``spell_s`` dropped, keepers given their team."""
    scored = sorted((r["frame"], float(p), r) for r, p in zip(rows, prob) if p >= threshold)
    kept: List[Tuple[float, Dict[str, Any]]] = []
    for frame, p, r in scored:
        if kept and frame - kept[-1][1]["frame"] <= nms_frames:
            if p > kept[-1][0]:
                kept[-1] = (p, r)
            continue
        kept.append((p, r))
    touches: List[Dict[str, Any]] = []
    for _, r in kept:
        if touches and touches[-1]["player_id"] == r["player_id"]:
            if r["frame"] - touches[-1]["aligned_frame_index"] < spell_s * ct.FPS:
                continue
        touches.append(
            {
                "aligned_frame_index": r["frame"],
                "player_id": r["player_id"],
                "team_id": r["team_id"],
                "player_xy_m": r["player_xy_m"],
                "ball_xy_m": r["ball_xy_m"],
                "restart": False,
            }
        )
    ct.resolve_keeper_teams(touches, (37.25, 27.75))
    return touches


def labelled(name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    _, pack, wid, _, _ = SETS[name]
    labels = json.loads((ROOT / pack / "labels.json").read_text(encoding="utf-8"))
    events = sorted((e for e in labels["events"] if e["window"] == wid), key=lambda e: e["aligned_frame"])
    return events, [e for e in events if e["kind"] == "touch"]


def evaluate(name: str, touches: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Quick score, as ``evaluate_touch_labels`` does it, from in-memory touches (team A/B paired by agreement)."""
    events, gt = labelled(name)
    pairs = match_in_time([e["aligned_frame"] for e in gt], [t["aligned_frame_index"] for t in touches], 15)
    recall, precision = len(pairs) / len(gt), len(pairs) / max(1, len(touches))
    teamed = [(gt[i]["team"], touches[j]["team_id"]) for i, j in pairs if touches[j]["team_id"] in ("team_a", "team_b")]
    straight = sum(pair in (("A", "team_a"), ("B", "team_b")) for pair in teamed)
    passes = ct.passes_from(touches)
    found, used = 0, set()
    for g in labelled_passes(events):
        match = [
            k
            for k, p in enumerate(passes)
            if k not in used
            and abs(p["from_frame"] - g["from_frame"]) <= 15
            and abs(p["to_frame"] - g["to_frame"]) <= 15
        ]
        if match:
            used.add(match[0])
            found += 1
    gp = labelled_passes(events)
    return {
        "touches": len(touches),
        "found": round(recall, 3),
        "real": round(precision, 3),
        "f1": round(2 * recall * precision / max(1e-9, recall + precision), 3),
        "right_team": round(max(straight, len(teamed) - straight) / max(1, len(teamed)), 3),
        "passes_found": round(found / max(1, len(gp)), 3),
        "completion_pct": round(100 * sum(p["success"] for p in passes) / max(1, len(passes)), 1),
        "labelled_completion_pct": round(100 * sum(p["completed"] for p in gp) / max(1, len(gp)), 1),
    }


def dataset(name: str, inputs: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    _, _, _, start, end = SETS[name]
    ball, pos = inputs[name]
    rows = candidates(ball, pos, start, end)
    _, gt = labelled(name)
    positives = {j for _, j in match_in_time([e["aligned_frame"] for e in gt], [r["frame"] for r in rows], 15)}
    y = np.array([1.0 if j in positives else 0.0 for j in range(len(rows))])
    return rows, np.array([r["x"] for r in rows]), y


def labelled_sets() -> List[str]:
    """The sets whose pack has labels: a window is registered before it is labelled."""
    return [name for name, (_, pack, _, _, _) in SETS.items() if (ROOT / pack / "labels.json").exists()]


def load_inputs(cache_dir: Path) -> Dict[str, Any]:
    cache = cache_dir / "touch_classifier_inputs.pkl"
    names = labelled_sets()
    if cache.exists():
        with cache.open("rb") as f:
            cached = pickle.load(f)
        if set(names) <= set(cached):
            return cached
    inputs: Dict[str, Any] = {}
    loaded: Dict[str, Any] = {}
    for name in names:
        run, _, _, start, end = SETS[name]
        if run not in loaded:
            ranges = [(s - 60, e + 60) for r, _, _, s, e in SETS.values() if r == run]
            ball = json.loads((ROOT / run / "ball_timeline.json").read_text(encoding="utf-8"))
            loaded[run] = (ball, ct.load_positions(ROOT / run / "field_positions_timeline.json", ranges))
        inputs[name] = loaded[run]
    with cache.open("wb") as f:
        pickle.dump(inputs, f)
    return inputs


def run(cache_dir: Path) -> Dict[str, Any]:
    inputs = load_inputs(cache_dir)
    data = {name: dataset(name, inputs) for name in labelled_sets()}
    report: Dict[str, Any] = {"candidate_ceiling": {}}
    for name, (rows, _, y) in data.items():
        report["candidate_ceiling"][name] = round(float(y.sum()) / len(labelled(name)[1]), 3)
    # The threshold comes from swapping the training windows; the test match is never looked at.
    swap: Dict[float, float] = {t: 0.0 for t in THRESHOLDS}
    for train, test in ((TRAIN[0], TRAIN[1]), (TRAIN[1], TRAIN[0])):
        predict, _ = fit_logreg(data[train][1], data[train][2])
        prob = predict(data[test][1])
        for t in THRESHOLDS:
            r = evaluate(test, decide(data[test][0], prob, t))
            swap[t] += r["f1"] + r["passes_found"]
    threshold = max(THRESHOLDS, key=lambda t: swap[t])
    predict, w = fit_logreg(np.vstack([data[n][1] for n in TRAIN]), np.concatenate([data[n][2] for n in TRAIN]))
    report["threshold"] = threshold
    report["weights_standardised"] = {f: round(float(v), 3) for f, v in zip(["bias"] + FEATURES, w)}
    report["scores"] = {}
    for name in data:
        _, _, _, start, end = SETS[name]
        report["scores"][name] = {
            "role": "test" if name in TEST else "train",
            "classifier": evaluate(name, decide(data[name][0], predict(data[name][1]), threshold)),
            "contact_rules": evaluate(name, ct.detect_touches(*inputs[name], start, end, ct.ContactSettings())),
        }
    return report


def model_config(cache_dir: Path, threshold: float) -> Dict[str, Any]:
    """The classifier trained on ``TRAIN`` as the production config read by ``touch_detection.load_touch_model``.
    Frame settings become seconds at the 30 fps the windows were recorded at."""
    inputs = load_inputs(cache_dir)
    X = np.vstack([dataset(n, inputs)[1] for n in TRAIN])
    y = np.concatenate([dataset(n, inputs)[2] for n in TRAIN])
    _, w = fit_logreg(X, y)
    s, fps = GENEROUS, ct.FPS
    return {
        "schema": "touch_classifier/1",
        "name": "touch_classifier.v1",
        "trained_on": {
            "sets": list(TRAIN),
            "labels": sorted({SETS[n][1] for n in TRAIN}),
            "how": "research/touch_classifier.py: L2 logistic regression (l2 1, 50 Newton steps) on standardised features",
            "threshold_from": "swapping the two training windows (F1 + passes found)",
        },
        "features": FEATURES,
        "standardise": {"mean": X.mean(0).round(10).tolist(), "std": (X.std(0) + 1e-9).round(10).tolist()},
        "weights": w.round(10).tolist(),
        "candidates": {
            "gap_fill_s": s.gap_fill_frames / fps,
            "smooth_s": s.smooth_frames / fps,
            "lag_s": round(s.lag_frames / fps, 6),
            "min_velocity_change_mps": s.min_velocity_change_mps,
            "peak_window_s": s.peak_window_frames / fps,
            "reach_m": s.reach_m,
            "seen_window_s": 15 / fps,
        },
        "decisions": {"threshold": threshold, "merge_s": NMS_FRAMES / fps, "spell_s": 0.25, "max_hold_s": s.max_hold_s},
        "validated_fps": [fps],
        "validation": {},
    }


def main(argv: Optional[List[str]] = None) -> int:
    global ROOT
    parser = argparse.ArgumentParser(description="Train the touch classifier on QF-1's labels, test it on QF-2's.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Where the loaded timelines are cached.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Checkout holding output/ and data_output/.")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--export-model", type=Path, default=None, help="Write the trained model's production config.")
    args = parser.parse_args(argv)
    ROOT = args.root
    report = run(args.cache_dir)
    if args.export_model:
        config = model_config(args.cache_dir, report["threshold"])
        args.export_model.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    text = json.dumps(report, indent=1)
    if args.out_json:
        args.out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
