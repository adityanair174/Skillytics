"""Score the still-lock Colab test (``product_pipeline/colab/ball_still_lock_window_test.ipynb``) by its fixed rule.

For each label (``base``: today's settings, ``still``: the still-lock setting) and match, the clip results are
spliced into the AWS run's raw ball tracks and the post-filter, camera fusion and touch stage are redone
(``refuse_ball``); the touch labels then score every window (``touch_harness``). The rule, written in the notebook
before the run:

1. the lock is gone: on all three QF-2 windows the right camera spends less of the window on one still spot and keeps
   more ball frames after the post-filter;
2. QF-2's three windows together: touches found up by at least 3 points, real touches down by at most 3 points;
3. no window worse by more than 3 points on the team touch count error, the pass count error or the completion gap;
4. QF-1 (both windows): touches found and real touches each within 2 points.

The first run (28 Nov 2026) failed it: the lock stayed on two windows because the spare ball is two balls side by
side. ``decide_tracker`` is the same rule judged only on what the tracker controls, proposed after that run because
rules 2 and 3 also measure the touch stage's extra touches, which a camera that sees more of the ball exposes. Both
are reported; which one decides a run is fixed before that run. ``--candidate split`` judges the results folder
``split`` (``...still_lock_split.json``) against ``base``.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.still_lock_decision \\
      --results <still_lock_results> --cache-dir <touch_harness caches> --work-dir <scratch> --out-json d.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ..touch_detection import load_touch_model
from .refuse_ball import write_bundle
from .touch_harness import build_run_cache, headline, production_touches, score_windows

MATCHES = {
    "qf1": ("output/aws_pilot/qf1_heldout_validated", ["qf1_touches_v1"]),
    "qf2": ("output/aws_pilot/qf2_auto_teams", ["qf2_touches_v1", "qf2_touches_v2", "qf2_touches_v3"]),
}
# The pack's window names (w1.., in pack order) for each labelled window, by aligned start frame.
WINDOW_STARTS = {5400: "qf1_touches_v1:w1", 28800: "qf1_touches_v1:w2", 9000: "qf2_touches_v1:w1"}
WINDOW_STARTS |= {27000: "qf2_touches_v2:w1", 0: "qf2_touches_v3:w1"}


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def camera_window_stats(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Per clip: ball frames in the window, and the share of them on the single most common 6-pixel spot."""
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*.json")):
        track = _load(path)
        start = int(track["test"]["window_start"])
        seen = [f for f in track["frames"] if f.get("ball_detected") and int(f["frame_index"]) >= start]
        cells = Counter((int(f["center_px"][0] // 6), int(f["center_px"][1] // 6)) for f in seen if f.get("center_px"))
        top = cells.most_common(1)[0][1] if cells else 0
        out[path.stem] = {
            "ball_frames": len(seen),
            "top_spot_share": round(top / max(1, len(seen)), 3),
            "wall_s": track["test"].get("wall_s"),
        }
    return out


def kept_in_windows(bundle: Path, camera: str, windows: Mapping[str, tuple]) -> Dict[str, int]:
    """Ball frames the post-filter kept in each labelled window, for one camera."""
    manifest = _load(bundle / "run_manifest.json")
    start = int(manifest["alignment"][f"{camera}_start_frame"])
    frames = _load(bundle / f"ball_tracks_{camera}.json")["frames"]
    out = {}
    for name, (a, b) in windows.items():
        out[name] = sum(1 for f in frames if f.get("ball_detected") and a + start <= int(f["frame_index"]) < b + start)
    return out


def decide(scores: Mapping[str, Mapping[str, Mapping[str, Any]]], cameras: Mapping[str, Any]) -> Dict[str, Any]:
    """The fixed rule, from each label's window headlines (``touch_harness.headline``) and camera stats."""
    base, still = scores["base"], scores["still"]
    qf2 = [k for k in base if k.startswith("qf2")]
    qf1 = [k for k in base if k.startswith("qf1")]

    def pooled(label: Mapping[str, Mapping[str, Any]], keys: List[str], what: str) -> float:
        labelled = sum(label[k]["labelled"] for k in keys)
        if what == "found":
            return sum(label[k]["found"] * label[k]["labelled"] for k in keys) / labelled
        runs = sum(label[k]["run"] for k in keys)
        return sum(label[k]["real"] * label[k]["run"] for k in keys) / runs

    lock = []
    for clip, stats in cameras["still"].items():
        if clip.startswith("qf2") and clip.endswith("right"):
            b = cameras["base"].get(clip) or {}
            lock.append(stats["top_spot_share"] < b.get("top_spot_share", 1.0))
    kept = [
        cameras["kept_still"][k] > cameras["kept_base"][k]
        for k in cameras["kept_still"]
        if k.startswith("qf2") and k in cameras["kept_base"]
    ]
    found_gain = 100 * (pooled(still, qf2, "found") - pooled(base, qf2, "found"))
    real_change = 100 * (pooled(still, qf2, "real") - pooled(base, qf2, "real"))
    worse = []
    for k in base:
        for what in ("touch_count_error", "pass_count_error"):
            if base[k][what] is not None and still[k][what] is not None:
                if 100 * (abs(still[k][what]) - abs(base[k][what])) > 3:
                    worse.append(f"{k} {what}")
        if base[k]["completion_gap"] is not None and still[k]["completion_gap"] is not None:
            if still[k]["completion_gap"] - base[k]["completion_gap"] > 3:
                worse.append(f"{k} completion_gap")
    qf1_ok = all(abs(100 * (still[k][what] - base[k][what])) <= 2 for k in qf1 for what in ("found", "real"))
    checks = {
        "1_lock_gone": bool(lock) and all(lock) and bool(kept) and all(kept),
        "2_qf2_found_up_3_real_down_at_most_3": found_gain >= 3 and real_change >= -3,
        "3_no_window_3_points_worse": not worse,
        "4_qf1_within_2_points": qf1_ok,
    }
    return {
        "checks": checks,
        "passes": all(checks.values()),
        "qf2_found_gain_points": round(found_gain, 1),
        "qf2_real_change_points": round(real_change, 1),
        "worse": worse,
    }


def decide_tracker(scores: Mapping[str, Mapping[str, Mapping[str, Any]]], cameras: Mapping[str, Any]) -> Dict[str, Any]:
    """The rule judged on what the tracker controls (proposed 2026-11-28, after the first run): the first run showed
    that a camera which lets go of a still object sees more of the real ball and so exposes more of the touch
    stage's extra touches (QF-2 00:00: touch count -3% -> +15%), so the count checks (rules 2's real touches and 3)
    cannot pass while the touch stage over-counts, whatever the tracker does. Counts are judged with the touch-stage
    fixes instead. Rules 1 and 4 as before; 2: QF-2's touches found up by at least 3 points; 3: no window loses more
    than 3 points of touches found."""
    base, still = scores["base"], scores["still"]
    original = decide(scores, cameras)
    lost = [k for k in base if 100 * (still[k]["found"] - base[k]["found"]) < -3]
    checks = {
        "1_lock_gone": original["checks"]["1_lock_gone"],
        "2_qf2_found_up_3": original["qf2_found_gain_points"] >= 3,
        "3_no_window_loses_3_points_found": not lost,
        "4_qf1_within_2_points": original["checks"]["4_qf1_within_2_points"],
    }
    return {"checks": checks, "passes": all(checks.values()), "found_lost": lost}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score the still-lock Colab test by its fixed rule.")
    parser.add_argument("--results", type=Path, required=True, help="still_lock_results (holding base/ and still/)")
    parser.add_argument("--cache-dir", type=Path, required=True, help="touch_harness caches of the AWS runs")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument(
        "--candidate", default="still", help="Results folder of the setting judged against base (still, split)."
    )
    args = parser.parse_args(argv)
    model = load_touch_model()
    scores: Dict[str, Dict[str, Any]] = {}
    cameras: Dict[str, Any] = {}
    # The candidate's results are judged under the key "still" whatever its folder is called.
    for label, folder in (("base", "base"), ("still", args.candidate)):
        cameras[label] = camera_window_stats(args.results / folder)
        scores[label] = {}
        kept: Dict[str, int] = {}
        for match, (run, packs) in MATCHES.items():
            run_dir = args.repo_root / run
            bundle = args.work_dir / f"{match}_{folder}"
            if not (bundle / "ball_timeline.json").exists():
                write_bundle(run_dir, bundle, args.results / folder, match)
            cache = build_run_cache(bundle, model)
            label_caches = []
            for pack in packs:
                with (args.cache_dir / f"labels_{run_dir.name}_{pack}.pkl").open("rb") as f:
                    label_caches.append(pickle.load(f))
            for key, score in score_windows(
                cache, label_caches, production_touches(cache, model), args.work_dir / f"scratch_{match}_{folder}"
            ).items():
                scores[label][key] = headline(score)
            windows = {name: (s, s + 9000) for s, name in WINDOW_STARTS.items() if name.startswith(match)}
            for camera in ("left", "right"):
                for name, count in kept_in_windows(bundle, camera, windows).items():
                    kept[f"{name}:{camera}"] = count
            with (args.work_dir / f"run_{match}_{folder}.pkl").open("wb") as f:
                pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        cameras[f"kept_{label}"] = {k: v for k, v in kept.items() if k.endswith("right")}
    decision = decide(scores, cameras)
    tracker = decide_tracker(scores, cameras)
    args.out_json.write_text(
        json.dumps(
            {
                "candidate": args.candidate,
                "scores": scores,
                "cameras": cameras,
                "decision": decision,
                "decision_tracker_only": tracker,
            },
            indent=1,
        )
    )
    for key in scores["base"]:
        b, s = scores["base"][key], scores["still"][key]
        print(
            f"{key:20} found {b['found']:.2f}->{s['found']:.2f} real {b['real']:.2f}->{s['real']:.2f} "
            f"touches {b['touch_count_error']:+.2f}->{s['touch_count_error']:+.2f} "
            f"passes {b['pass_count_error']:+.2f}->{s['pass_count_error']:+.2f}"
        )
    print(json.dumps({"rule_fixed_before_the_first_run": decision, "tracker_only_rule": tracker}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
