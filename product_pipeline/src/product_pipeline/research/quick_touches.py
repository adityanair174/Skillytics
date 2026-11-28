"""Quick touches: what the 0.4 s merge drops, and whether the contact signal separates two touches close together.

The touch stage keeps the likeliest candidate within ``merge_s`` (``touch_detection.decide``). On the still-lock runs
of 28 Nov 2026 merged quick touches were a third of the missed touches, but of the 507 candidates the merge dropped
only 48 (9%) were a missed labelled touch, and the real and the junk ones looked the same (probability, ball travel,
players apart, velocity change, distance to the player); the junk sat on camera switches no more often than real
touches did. The contact peaks exist for 76% of quick touches (another labelled touch within 0.4 s); a least-squares
contact signal did no better at the same number of peaks (playbook round 23). So a shorter merge is not safe on this
ball track. Re-run this on a better one (the 12-MP recording test) to see whether that has changed.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.quick_touches \\
      --cache-dir <dir with run_<name>.pkl> --diag-dir <dir with diag_<name>_<pack>.json> \\
      --run qf1_still:qf1_touches_v1 --run qf2_still:qf2_touches_v3 --out-json quick.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..touch_detection import _frames, contact_frames, load_touch_model, velocity_change
from .evaluate_touch_labels import match_in_time

QUICK_S = 0.4


def replay_merge(
    rows: Sequence[Mapping[str, Any]], probability: np.ndarray, threshold: float, merge_frames: int
) -> Tuple[List[Mapping[str, Any]], List[Tuple[Mapping[str, Any], int]]]:
    """``decide``'s merge: the kept candidates, and each dropped one with the index of the kept slot that took it."""
    scored = sorted(((r["frame"], float(p), i) for i, (r, p) in enumerate(zip(rows, probability)) if p >= threshold))
    kept: List[Tuple[float, Mapping[str, Any]]] = []
    dropped: List[Tuple[Mapping[str, Any], int]] = []
    for frame, p, i in scored:
        row = rows[i]
        if kept and frame - kept[-1][1]["frame"] <= merge_frames:
            if p > kept[-1][0]:
                dropped.append((kept[-1][1], len(kept) - 1))
                kept[-1] = (p, row)
            else:
                dropped.append((row, len(kept) - 1))
            continue
        kept.append((p, row))
    return [row for _, row in kept], dropped


def least_squares_change(xy: np.ndarray, w: int, fps: float) -> np.ndarray:
    """|slope after - slope before| in m/s, each slope a least-squares line over w + 1 frames ending or starting at i."""
    n = len(xy)
    out = np.full(n, np.nan)
    t = np.arange(w + 1, dtype=float)
    t -= t.mean()
    denom = float((t**2).sum())
    for i in range(w, n - w):
        a, b = xy[i - w : i + 1], xy[i : i + w + 1]
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        va = (t[:, None] * (a - a.mean(0))).sum(0) / denom
        vb = (t[:, None] * (b - b.mean(0))).sum(0) / denom
        out[i] = float(np.hypot(*(vb - va))) * fps
    return out


def quick_set(labelled: Sequence[int], frames: int) -> set:
    """Labelled touches with another labelled touch within ``frames``."""
    s = sorted(labelled)
    return {
        f for i, f in enumerate(s) if (i > 0 and f - s[i - 1] <= frames) or (i + 1 < len(s) and s[i + 1] - f <= frames)
    }


def peak_recall(peaks: Sequence[int], labelled: Sequence[int], tolerance: int) -> Dict[int, bool]:
    """Whether each labelled touch has a peak within ``tolerance`` frames."""
    p = np.asarray(sorted(peaks))
    out = {}
    for f in labelled:
        k = int(np.searchsorted(p, f))
        near = [abs(int(p[j]) - f) for j in (k - 1, k) if 0 <= j < len(p)]
        out[f] = bool(near) and min(near) <= tolerance
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="What the touch merge drops, and quick touches in the contact signal.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="touch_harness run caches (run_<name>.pkl).")
    parser.add_argument(
        "--diag-dir", type=Path, required=True, help="diagnose_ball_events outputs (diag_<name>_<pack>)."
    )
    parser.add_argument("--run", action="append", required=True, help="RUN_NAME:PACK[,PACK...]")
    parser.add_argument("--tolerance-frames", type=int, default=6)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    model = load_touch_model()
    groups: Dict[str, Counter] = defaultdict(Counter)
    detector: Dict[str, Counter] = defaultdict(Counter)
    for spec in args.run:
        name, packs = spec.split(":", 1)
        with (args.cache_dir / f"run_{name}.pkl").open("rb") as f:
            cache = pickle.load(f)
        fps, xy = float(cache["fps"]), cache["xy"]
        probability = np.where(cache["stopped"], 0.0, cache["raw_probability"])
        kept, dropped = replay_merge(cache["rows"], probability, model.threshold, _frames(model.merge_s, fps))
        quick_frames = _frames(QUICK_S, fps)
        signals = {"three_point": velocity_change(xy, _frames(model.lag_s, fps), fps)}
        signals["least_squares"] = least_squares_change(xy, _frames(model.lag_s, fps), fps)
        for pack in packs.split(","):
            diag = json.loads((args.diag_dir / f"diag_{name}_{pack}.json").read_text(encoding="utf-8"))
            for window in diag["windows"].values():
                events, (start, end) = window["events"], (window["window"]["start"], window["window"]["end"])
                missed = sorted(m["frame"] for m in events["missed"])
                drops = [(row, k) for row, k in dropped if start <= int(row["frame"]) < end]
                real = {j for _, j in match_in_time(missed, [int(r["frame"]) for r, _ in drops], 15)}
                for j, (row, k) in enumerate(drops):
                    keeper = kept[k]
                    who = (
                        "same_player"
                        if row["player_id"] == keeper["player_id"]
                        else ("teammate" if row.get("team_id") == keeper.get("team_id") else "opponent")
                    )
                    groups[who]["real" if j in real else "junk"] += 1
                labelled = sorted([m["label_frame"] for m in events["matched"]] + missed)
                quick = quick_set(labelled, quick_frames)
                for name_, change in signals.items():
                    peaks = [start + p for p in contact_frames(change[start:end], model.min_velocity_change_mps, 3)]
                    hits = peak_recall(peaks, labelled, args.tolerance_frames)
                    detector[name_]["peaks"] += len(peaks)
                    detector[name_]["labelled"] += len(labelled)
                    detector[name_]["quick"] += len(quick)
                    detector[name_]["quick_hit"] += sum(hits[f] for f in quick)
                    detector[name_]["other_hit"] += sum(hits[f] for f in labelled if f not in quick)
    result: Dict[str, Any] = {"merged_away": {}, "contact_signal": {}}
    for who, c in groups.items():
        total = c["real"] + c["junk"]
        result["merged_away"][who] = {"real": c["real"], "junk": c["junk"], "real_share": round(c["real"] / total, 3)}
        print(f"merged away, {who:11}: real {c['real']:3d}, junk {c['junk']:3d} ({c['real'] / total:.0%} real)")
    for name_, c in detector.items():
        row = {
            "peaks_per_labelled_touch": round(c["peaks"] / c["labelled"], 2),
            "quick_touches": c["quick"],
            "quick_recall": round(c["quick_hit"] / max(1, c["quick"]), 3),
            "other_recall": round(c["other_hit"] / max(1, c["labelled"] - c["quick"]), 3),
        }
        result["contact_signal"][name_] = row
        print(f"contact signal {name_:13}: {row}")
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
