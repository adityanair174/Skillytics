"""Train the pipeline's dead-ball model (``configs/dead_ball_filter.v1.json``) on every labelled window.

The model of ``dead_ball_filter`` (rule C of the ball-stats benchmark): a logistic regression over its ``FEATURES``,
real touches against dead-ball extras, on the touch classifier's touches without any dead-ball marks; each touch's
log-odds averaged with its neighbours within ``--span-s`` (its own counted ``--own-weight`` times); the threshold loses
``--real-loss`` of the real touches. The validation block records the leave-one-window-out check of the same recipe
and the team touch counts it gave (``count_rules``), and keeps team touches closed until a match from the ground
itself passes the same check.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.train_dead_ball_filter \\
      --cache-dir <touch_harness caches> --timeline-root <bundles> --run qf1_split:qf1_touches_v1 \\
      --run qf2_split:qf2_touches_v1,qf2_touches_v2,qf2_touches_v3 --count-check count_rules_ruleC.json \\
      --out product_pipeline/configs/dead_ball_filter.v1.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..dead_ball_filter import DEAD_BALL_MODEL_SCHEMA, FEATURES, PROBABILITY_CLIP
from ..touch_detection import load_touch_model
from .dead_ball_touches import (
    camera_positions,
    fit,
    label_touches,
    leave_one_window_out_smoothed,
    neighbour_average,
    predict,
    touch_features,
)
from .touch_harness import production_touches


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train the pipeline's dead-ball model on every labelled window.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--timeline-root", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="RUN_NAME:PACK[,PACK...]")
    parser.add_argument("--real-loss", type=float, default=0.10)
    parser.add_argument("--span-s", type=float, default=5.0)
    parser.add_argument("--own-weight", type=float, default=3.0)
    parser.add_argument("--count-check", type=Path, required=True, help="count_rules --out-json of the same recipe")
    parser.add_argument("--name", default="dead_ball_filter.v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    model = load_touch_model(with_dead_ball=False)
    X_all, labels, windows, frames = [], [], [], []
    fps = 30.0
    for spec in args.run:
        name, packs = spec.split(":", 1)
        with (args.cache_dir / f"run_{name}.pkl").open("rb") as f:
            cache = pickle.load(f)
        fps = float(cache["fps"])
        touches = production_touches(cache, model)["touch_events"]
        X = touch_features(cache, touches, camera_positions(args.timeline_root / name / "ball_timeline.json"))
        index = {int(t["aligned_frame_index"]): k for k, t in enumerate(touches)}
        for pack in packs.split(","):
            with (args.cache_dir / f"labels_{name}_{pack}.pkl").open("rb") as f:
                label_cache = pickle.load(f)
            for window, kind, frame in label_touches(touches, label_cache):
                X_all.append(X[index[frame]])
                labels.append(kind)
                windows.append(window)
                frames.append(frame)
    X, labels_a, windows_a, frames_a = np.asarray(X_all), np.asarray(labels), np.asarray(windows), np.asarray(frames)
    span = int(round(args.span_s * fps))
    _, tally = leave_one_window_out_smoothed(X, labels_a, windows_a, frames_a, args.real_loss, span, args.own_weight)
    train = (labels_a == "real") | (labels_a == "dead")
    final = fit(X[train], (labels_a[train] == "dead").astype(float))
    p = np.clip(predict(final, X), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    scores = neighbour_average(np.log(p / (1 - p)), windows_a, frames_a, span, args.own_weight)
    threshold = float(np.quantile(scores[labels_a == "real"], 1 - args.real_loss))
    in_sample = {kind: int(((scores > threshold) & (labels_a == kind)).sum()) for kind in ("real", "dead", "other")}
    check = json.loads(args.count_check.read_text(encoding="utf-8"))["windows"]
    team_errors = {
        key: [row["teams"][t]["touch_count_error"] for t in ("A", "B")] for key, row in sorted(check.items())
    }
    worst = max(abs(v) for pair in team_errors.values() for v in pair)
    payload: Dict[str, Any] = {
        "schema": DEAD_BALL_MODEL_SCHEMA,
        "name": args.name,
        "features": list(FEATURES),
        "standardise": {
            "mean": [round(float(v), 10) for v in final["mean"]],
            "std": [round(float(v), 10) for v in final["std"]],
        },
        "weights": [round(float(v), 10) for v in final["weights"]],
        "neighbours": {"span_s": args.span_s, "own_weight": args.own_weight},
        "threshold_log_odds": round(threshold, 6),
        "trained_on": {
            "runs": list(args.run),
            "how": "research/train_dead_ball_filter.py: L2 logistic regression (l2 1, 60 Newton steps), real against "
            "dead-ball extras, on the touch classifier's touches of the labelled windows (still-lock fix on)",
            "touches": {kind: int((labels_a == kind).sum()) for kind in ("real", "dead", "other")},
            "threshold_from": f"loses {args.real_loss:.0%} of the real touches, after the neighbour average",
            "in_sample_marked": in_sample,
        },
        "validation": {
            "dead_balls_leave_one_window_out": tally,
            "team_touches": {
                "passes": False,
                "check": "every team's touch count within 20% of the labels on every labelled window",
                "labelled_windows": {
                    "passes": worst <= 0.20,
                    "worst": round(worst, 3),
                    "team_touch_count_errors_A_B": team_errors,
                    "how": "count_rules (rule C) with each window's dead-ball model trained on the other windows; "
                    "benchmark playbook rounds 24 and 28",
                },
                "this_ground": {
                    "passes": None,
                    "needed": "two labelled windows of a match recorded on the pilot rig (BALL_STATS_PLAN_2026_12)",
                },
                "why": "QF-1 and QF-2 come from another camera pose, recorder and year; team touches open (passes: true) "
                "once a match from the pilot rig passes the same check.",
            },
        },
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "threshold_log_odds": payload["threshold_log_odds"],
                "trained_on": payload["trained_on"]["touches"],
                "in_sample_marked": in_sample,
                "lowo": tally,
                "worst_team_touch_error": worst,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
