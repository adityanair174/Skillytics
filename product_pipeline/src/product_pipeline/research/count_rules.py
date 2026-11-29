"""Count rules for team touches: the dead-ball touch filter and counting a player's quick repeat touches once.

Duplicate touches (an extra contact within 1 s of a real one) cannot be told from real quick touches one by one: on the
still-lock windows of 28 Nov 2026 a player's middle contacts match a tapped touch as often as first ones (69% / 68%),
real second touches are as common as extras even 0.4-0.6 s apart, the extra comes first as often as second, and fake
passes move the ball as far as real ones (playbook round 21). Rounds 11 and 16 found the same. A count can still be
right when single touches are not, so this scores whole-window counts per team under two rules:

- ``same_player_merge``: a player's touches within ``same_player_s`` of each other count once (the likelier is kept).
  The tap-along counts a burst of contacts by one player as one touch; this never changes passes or who has the ball.
- the per-touch dead-ball filter of ``dead_ball_touches``, trained leave-one-window-out at a set loss of real touches;
  with ``--neighbours-s`` each touch's score is averaged with its neighbours' first (dead balls come in runs).

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.count_rules \\
      --cache-dir <dir with run_<name>.pkl and labels_<name>_<pack>.pkl> --run qf1_still:qf1_touches_v1 \\
      --run qf2_still:qf2_touches_v1,qf2_touches_v2,qf2_touches_v3 --timeline-root <dir with <name>/ball_timeline.json> \\
      --real-loss 0.02 --same-player-s 0.8 --out-json rules.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..touch_detection import load_touch_model
from .dead_ball_touches import (
    camera_positions,
    label_touches,
    leave_one_window_out,
    leave_one_window_out_smoothed,
    touch_features,
)
from .touch_harness import finish_touches, headline, production_touches, score_windows


def same_player_merge(touches: Sequence[Mapping[str, Any]], fps: float, seconds: float) -> List[Dict[str, Any]]:
    """A player's touches within ``seconds`` of their previous kept touch count once; the likelier is kept."""
    kept: List[Dict[str, Any]] = []
    for touch in sorted(touches, key=lambda t: int(t["aligned_frame_index"])):
        if kept and seconds > 0:
            last = kept[-1]
            gap = int(touch["aligned_frame_index"]) - int(last["aligned_frame_index"])
            if last["player_id"] == touch["player_id"] and gap <= seconds * fps:
                if float(touch.get("probability") or 0.0) > float(last.get("probability") or 0.0):
                    kept[-1] = dict(touch)
                continue
        kept.append(dict(touch))
    return kept


def _fresh(touches: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Touches without the possession fields ``finish_touches`` recomputes."""
    out = []
    for touch in touches:
        touch = dict(touch)
        touch.pop("segment_length_frames", None)
        touch.pop("segment_end_frame", None)
        out.append(touch)
    return out


def team_rows(scores: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per window: each team's touch and pass count errors and completion gap, and the window's found/real."""
    rows = {}
    for key, score in scores.items():
        h = headline(score)
        teams = h.get("teams") or {}
        rows[key] = {
            "found": h["found"],
            "real": h["real"],
            "touch_count_error": h["touch_count_error"],
            "pass_count_error": h["pass_count_error"],
            "pass_count_error_known": h.get("pass_count_error_known"),
            "tackles": h.get("tackles"),
            "teams": {
                team: {
                    k: (teams.get(team) or {}).get(k)
                    for k in (
                        "touch_count_error",
                        "pass_count_error",
                        "pass_count_error_known",
                        "completion_gap",
                        "completion_gap_known",
                        "tackles_won",
                    )
                }
                for team in ("A", "B")
            },
        }
    return rows


def rule_touches(
    cache_dir: Path,
    run_specs: Sequence[str],
    timeline_root: Path,
    *,
    real_loss: float = 0.02,
    neighbours_s: float = 0.0,
    own_weight: float = 1.0,
    same_player_s: float = 0.8,
    dead_ball: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Each run's touches under the rules: {run name: {"cache", "labels", "touches"}}, ``touches`` as
    ``finish_touches`` returns them. ``run_specs`` are RUN_NAME:PACK[,PACK...]."""
    model = load_touch_model(with_dead_ball=False)  # the touches the dead-ball filter is judged on
    runs: Dict[str, Dict[str, Any]] = {}
    X_all, labels, windows, frames, owners = [], [], [], [], []
    for spec in run_specs:
        name, packs = spec.split(":", 1)
        with (cache_dir / f"run_{name}.pkl").open("rb") as f:
            cache = pickle.load(f)
        label_caches = []
        for pack in packs.split(","):
            with (cache_dir / f"labels_{name}_{pack}.pkl").open("rb") as f:
                label_caches.append(pickle.load(f))
        touches = production_touches(cache, model)["touch_events"]
        X = touch_features(cache, touches, camera_positions(timeline_root / name / "ball_timeline.json"))
        index = {int(t["aligned_frame_index"]): k for k, t in enumerate(touches)}
        for lc in label_caches:
            for window, kind, frame in label_touches(touches, lc):
                X_all.append(X[index[frame]])
                labels.append(kind)
                windows.append(window)
                frames.append(frame)
                owners.append(name)
        runs[name] = {"cache": cache, "labels": label_caches, "touches": touches}
    dropped: Dict[str, set] = {name: set() for name in runs}
    if dead_ball:
        Xa, la, wa = np.asarray(X_all), np.asarray(labels), np.asarray(windows)
        if neighbours_s > 0:
            fps = float(next(iter(runs.values()))["cache"]["fps"])
            drop, _ = leave_one_window_out_smoothed(
                Xa, la, wa, np.asarray(frames), real_loss, int(round(neighbours_s * fps)), own_weight
            )
        else:
            drop, _ = leave_one_window_out(Xa, la, wa, real_loss)
        for i, frame in enumerate(frames):
            if drop[i]:
                dropped[owners[i]].add(frame)
    out: Dict[str, Dict[str, Any]] = {}
    for name, run in runs.items():
        cache = run["cache"]
        kept = [t for t in _fresh(run["touches"]) if int(t["aligned_frame_index"]) not in dropped[name]]
        kept = same_player_merge(kept, float(cache["fps"]), same_player_s)
        out[name] = {"cache": cache, "labels": run["labels"], "touches": finish_touches(cache, kept, model)}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Team touch counts under the dead-ball filter and same-player merge.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="touch_harness caches.")
    parser.add_argument("--run", action="append", required=True, help="RUN_NAME:PACK[,PACK...]")
    parser.add_argument("--timeline-root", type=Path, required=True, help="Folder holding RUN_NAME/ball_timeline.json")
    parser.add_argument("--real-loss", type=float, default=0.02, help="Dead-ball filter: share of real touches lost.")
    parser.add_argument("--same-player-s", type=float, default=0.8, help="0 turns the same-player merge off.")
    parser.add_argument("--no-dead-ball", action="store_true")
    parser.add_argument(
        "--neighbours-s", type=float, default=0.0, help="Dead-ball filter: average with touches this close (0: off)."
    )
    parser.add_argument("--own-weight", type=float, default=1.0, help="With --neighbours-s: the touch's own weight.")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    runs = rule_touches(
        args.cache_dir,
        args.run,
        args.timeline_root,
        real_loss=args.real_loss,
        neighbours_s=args.neighbours_s,
        own_weight=args.own_weight,
        same_player_s=args.same_player_s,
        dead_ball=not args.no_dead_ball,
    )
    result: Dict[str, Any] = {
        "real_loss": None if args.no_dead_ball else args.real_loss,
        "neighbours_s": args.neighbours_s,
        "own_weight": args.own_weight,
        "same_player_s": args.same_player_s,
        "windows": {},
    }
    for name, run in runs.items():
        scores = score_windows(run["cache"], run["labels"], run["touches"], args.cache_dir / f"scratch_rules_{name}")
        for key, row in team_rows(scores).items():
            result["windows"][key] = row
            t = row["teams"]
            print(
                f"{key:20} touches A {t['A']['touch_count_error']:+.0%} B {t['B']['touch_count_error']:+.0%}"
                f" | passes A {t['A']['pass_count_error']:+.0%} B {t['B']['pass_count_error']:+.0%}"
                f" (known players A {t['A']['pass_count_error_known']:+.0%} B {t['B']['pass_count_error_known']:+.0%})"
                f" | completion gap A {t['A']['completion_gap_known']} B {t['B']['completion_gap_known']}"
                f" | found {row['found']:.2f} real {row['real']:.2f}"
            )
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
