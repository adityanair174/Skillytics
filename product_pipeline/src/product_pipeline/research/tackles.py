"""Tackles against the labels: why the run's tackles are not the labels', and two steadier counts tried instead.

A tackle is a change of team between two consecutive touches less than ``TACKLE_MAX_DISTANCE_M`` apart
(``game_analytics.classify_ball_moves``, the labels and the run alike). Every touch given to the wrong team makes up
to two such changes, so with 14-20% of touches on the wrong team (benchmark playbook round 25) the run's tackles are
mostly not real: on the still-lock runs of 28 Nov 2026, with rule C touches, 8 of its 58 tackles match one of the
labels' 37 (round 27). This reports, per labelled window:

- each run tackle that matches no labelled tackle, by cause (``tackle_causes``);
- ``balls_won``: changes of team (tackles, or tackles and interceptions) after which the winner also has the next
  touch, the same rule on both sequences;
- ``possession_changes``: changes of team between possession spells of at least ``hold_s`` (shorter spells folded
  away). Its two teams' counts differ by at most one, so it measures how often the ball changes hands, not who won it.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.tackles \\
      --cache-dir <touch_harness caches> --diag-dir <diagnose_ball_events outputs> --timeline-root <bundles> \\
      --run qf1_still:qf1_touches_v1 --real-loss 0.10 --neighbours-s 5 --own-weight 3 --same-player-s 0
"""

from __future__ import annotations

import argparse
import contextlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from . import evaluate_touch_labels as scorer
from .count_rules import rule_touches
from .evaluate_touch_labels import match_in_time
from .touch_harness import score_windows

Sequence_ = List[Dict[str, Any]]


@contextlib.contextmanager
def captured_sequences() -> Iterator[List[Tuple[Sequence_, List[Dict[str, Any]]]]]:
    """Every (touch sequence, moves) the scorer classifies, labels first then the run, window by window."""
    seen: List[Tuple[Sequence_, List[Dict[str, Any]]]] = []
    original = scorer.classify_ball_moves

    def spy(sequence, *args, **kwargs):
        moves, counts = original(sequence, *args, **kwargs)
        seen.append((list(sequence), moves))
        return moves, counts

    scorer.classify_ball_moves = spy
    try:
        yield seen
    finally:
        scorer.classify_ball_moves = original


def tackle_causes(
    labelled: Sequence_,
    labelled_moves: Sequence[Mapping[str, Any]],
    run: Sequence_,
    run_moves: Sequence[Mapping[str, Any]],
    extra_cause: Mapping[int, str],
    tolerance: int = 15,
) -> Dict[str, int]:
    """The run's tackles: those matching a labelled tackle, and why each other one does not."""
    lt = [m for m in labelled_moves if m["kind"] == "tackle"]
    rt = [m for m in run_moves if m["kind"] == "tackle"]
    matched = {j for _, j in scorer._match_passes(lt, rt, tolerance)}
    to_label = {j: i for i, j in match_in_time([s["frame"] for s in labelled], [s["frame"] for s in run], tolerance)}
    index = {s["frame"]: k for k, s in enumerate(run)}
    causes: Counter = Counter()
    for j, move in enumerate(rt):
        if j in matched:
            causes["matches_a_labelled_tackle"] += 1
            continue
        la, lb = to_label.get(index[move["from_frame"]]), to_label.get(index[move["to_frame"]])
        if lb is None:
            causes["winning_touch_extra:" + extra_cause.get(int(move["to_frame"]), "other")] += 1
        elif la is None:
            causes["losing_touch_extra:" + extra_cause.get(int(move["from_frame"]), "other")] += 1
        elif lb == la + 1:
            a, b = labelled[la], labelled[lb]
            if a.get("player") is None or b.get("player") is None:
                causes["labels_player_unknown"] += 1
            elif a["team"] == b["team"]:
                causes["labels_same_team"] += 1
            else:
                causes["labels_change_of_team_3m_or_more"] += 1
        else:
            causes["run_missed_a_touch_between"] += 1
    return dict(causes)


def balls_won(sequence: Sequence_, moves: Sequence[Mapping[str, Any]], kinds: Sequence[str]) -> Dict[str, int]:
    """Per team: changes of team of the given kinds ("tackle", "intercepted") after which the winner has the next
    touch too (not a restart)."""
    index = {s["frame"]: k for k, s in enumerate(sequence)}
    out: Counter = Counter()
    for move in moves:
        kind = "tackle" if move["kind"] == "tackle" else move.get("outcome")
        b = index.get(move["to_frame"])
        if kind not in kinds or b is None or b + 1 >= len(sequence):
            continue
        following = sequence[b + 1]
        if (
            not following.get("restart")
            and following.get("team") is not None
            and following["team"] == sequence[b]["team"]
        ):
            out[sequence[b]["team"]] += 1
    return dict(out)


def possession_changes(sequence: Sequence_, hold_s: float, fps: float = 30.0) -> Dict[str, int]:
    """Per team taking the ball: changes of team between possession spells lasting at least ``hold_s``; a shorter
    spell is folded away (shortest first) and its neighbours of the same team joined."""
    spells: List[List[Any]] = []
    for touch in sequence:
        team = touch.get("team")
        if team is not None and (not spells or spells[-1][0] != team):
            spells.append([team, int(touch["frame"])])
    while len(spells) > 2:
        lengths = [(spells[k + 1][1] - spells[k][1]) / fps for k in range(len(spells) - 1)]
        k = min(range(len(lengths)), key=lambda i: lengths[i])
        if lengths[k] >= hold_s:
            break
        del spells[k]
        joined: List[List[Any]] = [spells[0]]
        for spell in spells[1:]:
            if spell[0] != joined[-1][0]:
                joined.append(spell)
        spells = joined
    out: Counter = Counter(spell[0] for spell in spells[1:])
    return dict(out)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tackles against the labels, and steadier counts tried instead.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--diag-dir", type=Path, required=True, help="diag_<run>_<pack>.json from diagnose_ball_events")
    parser.add_argument("--timeline-root", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="RUN_NAME:PACK[,PACK...]")
    parser.add_argument("--real-loss", type=float, default=0.10)
    parser.add_argument("--neighbours-s", type=float, default=5.0)
    parser.add_argument("--own-weight", type=float, default=3.0)
    parser.add_argument("--same-player-s", type=float, default=0.0)
    parser.add_argument("--hold-s", type=float, default=1.0)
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
    )
    result: Dict[str, Any] = {}
    for name, run in runs.items():
        extra: Dict[int, str] = {}
        for path in sorted(args.diag_dir.glob(f"diag_{name}_*.json")):
            for window in json.loads(path.read_text(encoding="utf-8"))["windows"].values():
                extra.update({int(e["frame"]): e["cause"] for e in window["events"]["extra"]})
        for lc in run["labels"]:
            for window in lc["windows"]:
                with captured_sequences() as seen:
                    scores = score_windows(
                        run["cache"],
                        [dict(lc, windows=[window])],
                        run["touches"],
                        args.cache_dir / f"scratch_tk_{name}",
                    )
                key = f"{Path(lc['pack_dir']).name}:{window}"
                (labelled, lmoves), (run_seq, rmoves) = seen[0], seen[1]
                mapping = scores[key]["team"]["mapping"]
                row = {
                    "labelled_tackles": sum(1 for m in lmoves if m["kind"] == "tackle"),
                    "run_tackles": sum(1 for m in rmoves if m["kind"] == "tackle"),
                    "causes": tackle_causes(labelled, lmoves, run_seq, rmoves, extra),
                }
                for label, kinds in (("tackles_that_stick", ("tackle",)), ("balls_won", ("tackle", "intercepted"))):
                    lw, rw = balls_won(labelled, lmoves, kinds), balls_won(run_seq, rmoves, kinds)
                    row[label] = {letter: [lw.get(letter, 0), rw.get(mapping[letter], 0)] for letter in ("A", "B")}
                lw, rw = possession_changes(labelled, args.hold_s), possession_changes(run_seq, args.hold_s)
                row["possession_changes"] = [sum(lw.values()), sum(rw.values())]
                result[key] = row
                print(f"{key:20} {json.dumps(row)}")
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
