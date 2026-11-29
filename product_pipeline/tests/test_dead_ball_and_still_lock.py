"""Dead-ball touch classifier helpers and the still-lock test's fixed decision rule."""

from __future__ import annotations

import numpy as np
from product_pipeline.research.dead_ball_touches import (
    ball_outs,
    fit,
    label_touches,
    leave_one_window_out,
    leave_one_window_out_smoothed,
    neighbour_average,
    predict,
)
from product_pipeline.research.still_lock_decision import decide, decide_tracker


def test_the_ball_is_out_after_three_frames_over_the_margin():
    raw = np.full((12, 2), np.nan)
    raw[:, 1] = 10.0
    raw[:, 0] = [5, 5, -0.5, -0.6, -0.7, -0.8, 5, -0.4, -0.4, 5, np.nan, 5]
    outs, margin = ball_outs({"field_size": (37.25, 27.75), "raw_xy": raw, "n": 12})
    assert outs.tolist() == [2]  # 7-8 are out for only two frames
    assert margin[2] == -0.5 and margin[10] == np.inf


def test_touches_are_real_dead_or_other_against_the_labels():
    labels = {
        "pack_dir": "/x/qf9_touches_v1",
        "windows": ["w1"],
        "pack": {"windows": [{"id": "w1", "start_aligned": 0, "end_aligned": 1000}]},
        "labels": {
            "events": [
                {"window": "w1", "kind": "touch", "aligned_frame": 100},
                {"window": "w1", "kind": "stoppage", "aligned_frame": 200},
                {"window": "w1", "kind": "touch", "aligned_frame": 500},
            ]
        },
    }
    touches = [{"aligned_frame_index": f} for f in (102, 300, 510, 700, 1200)]
    assert label_touches(touches, labels) == [
        ("qf9_touches_v1:w1", "real", 102),
        ("qf9_touches_v1:w1", "dead", 300),  # between the stoppage and the restart touch
        ("qf9_touches_v1:w1", "real", 510),
        ("qf9_touches_v1:w1", "other", 700),
    ]


def test_leave_one_window_out_drops_what_the_other_windows_call_dead():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (60, 2)), rng.normal(4, 1, (20, 2))])
    labels = np.array(["real"] * 60 + ["dead"] * 20)
    windows = np.array(["a", "b"] * 40)
    model = fit(X, (labels == "dead").astype(float))
    assert predict(model, np.array([[4.0, 4.0]]))[0] > 0.9 > predict(model, np.array([[0.0, 0.0]]))[0]
    drop, tally = leave_one_window_out(X, labels, windows, real_loss=0.02)
    # About 2% of real touches are lost by design; with 30 a window, sampling noise allows a few.
    assert tally["a"]["dead"] + tally["b"]["dead"] >= 18 and tally["a"]["real"] + tally["b"]["real"] <= 4
    assert drop.sum() == sum(t["dead"] + t["real"] + t["other"] for t in tally.values())


def test_neighbour_average_stays_inside_the_window_and_weighs_the_touch_itself():
    score = np.array([1.0, 3.0, 5.0, 9.0])
    windows = np.array(["a", "a", "a", "b"])
    frames = np.array([0, 10, 100, 5])
    out = neighbour_average(score, windows, frames, span_frames=30, own_weight=3.0)
    # 0 and 10 are neighbours; 100 is too far; the touch in window b has none (frame 5 is another window's).
    assert out.tolist() == [(3 * 1 + 3) / 4, (3 * 3 + 1) / 4, 5.0, 9.0]


def _dead_ball_windows():
    """Two windows: real touches every second with a spread of evidence, then a dead ball of four touches, one of
    which shows little dead-ball evidence of its own (a restart set up quickly, say)."""
    X, labels, windows, frames = [], [], [], []
    for w in ("a", "b"):
        for k, value in enumerate(np.linspace(-1.5, 1.5, 31)):
            X.append([value]), labels.append("real"), windows.append(w), frames.append(30 * k)
        for frame, value in ((1000, 4.0), (1020, 4.5), (1030, 0.8), (1040, 3.5)):
            X.append([value]), labels.append("dead"), windows.append(w), frames.append(frame)
    return np.array(X), np.array(labels), np.array(windows), np.array(frames)


def test_averaging_with_neighbours_catches_a_weak_touch_inside_a_dead_ball():
    X, labels, windows, frames = _dead_ball_windows()
    weak = frames == 1030
    per_touch, _ = leave_one_window_out(X, labels, windows, real_loss=0.05)
    smoothed, tally = leave_one_window_out_smoothed(X, labels, windows, frames, 0.05, span_frames=30, own_weight=1.0)
    assert not per_touch[weak].any()
    assert smoothed[weak].all() and smoothed[labels == "dead"].all()
    assert tally["a"]["real"] <= 2 and tally["b"]["real"] <= 2


def _headline(found, real, labelled=100, run=100, touch=0.0, passes=0.0, gap=5.0):
    return {
        "found": found,
        "real": real,
        "labelled": labelled,
        "run": run,
        "touch_count_error": touch,
        "pass_count_error": passes,
        "completion_gap": gap,
    }


def test_still_lock_passes_only_on_its_fixed_rule():
    base = {
        "qf1_touches_v1:w1": _headline(0.88, 0.63),
        "qf2_touches_v1:w1": _headline(0.68, 0.75, touch=-0.09),
        "qf2_touches_v2:w1": _headline(0.69, 0.78, touch=-0.12),
    }
    still = {
        "qf1_touches_v1:w1": _headline(0.88, 0.64),
        "qf2_touches_v1:w1": _headline(0.74, 0.74, touch=-0.05),
        "qf2_touches_v2:w1": _headline(0.73, 0.77, touch=-0.08),
    }
    cameras = {
        "base": {"qf2_w1_right": {"top_spot_share": 0.7}, "qf2_w2_right": {"top_spot_share": 0.8}},
        "still": {"qf2_w1_right": {"top_spot_share": 0.1}, "qf2_w2_right": {"top_spot_share": 0.2}},
        "kept_base": {"qf2_touches_v1:w1:right": 900, "qf2_touches_v2:w1:right": 800},
        "kept_still": {"qf2_touches_v1:w1:right": 3000, "qf2_touches_v2:w1:right": 2500},
    }
    result = decide({"base": base, "still": still}, cameras)
    assert result["passes"] is True and result["qf2_found_gain_points"] == 5.0
    # Real touches down 4 points on QF-2: fails rule 2.
    worse = {k: dict(v, real=v["real"] - 0.04) if k.startswith("qf2") else v for k, v in still.items()}
    assert decide({"base": base, "still": worse}, cameras)["checks"]["2_qf2_found_up_3_real_down_at_most_3"] is False
    # A window's touch count 4 points further off: fails rule 3.
    off = dict(still, **{"qf2_touches_v1:w1": dict(still["qf2_touches_v1:w1"], touch_count_error=-0.13)})
    assert decide({"base": base, "still": off}, cameras)["worse"] == ["qf2_touches_v1:w1 touch_count_error"]


def test_tracker_only_rule_ignores_the_touch_stage_counts_but_not_lost_touches():
    base = {
        "qf1_touches_v1:w1": _headline(0.88, 0.63, touch=0.40),
        "qf2_touches_v1:w1": _headline(0.68, 0.75, touch=-0.09),
        "qf2_touches_v3:w1": _headline(0.68, 0.70, touch=-0.03, passes=0.07),
    }
    # The camera lets go: more touches found, and the touch stage's extras show (QF-2 00:00 in the first run).
    still = dict(base)
    still["qf2_touches_v1:w1"] = _headline(0.73, 0.70, touch=0.10)
    still["qf2_touches_v3:w1"] = _headline(0.74, 0.65, touch=0.15, passes=0.30)
    cameras = {
        "base": {"qf2_w1_right": {"top_spot_share": 0.45}, "qf2_w3_right": {"top_spot_share": 0.7}},
        "still": {"qf2_w1_right": {"top_spot_share": 0.1}, "qf2_w3_right": {"top_spot_share": 0.1}},
        "kept_base": {"qf2_touches_v1:w1:right": 1745, "qf2_touches_v3:w1:right": 2231},
        "kept_still": {"qf2_touches_v1:w1:right": 5000, "qf2_touches_v3:w1:right": 5467},
    }
    scores = {"base": base, "still": still}
    assert decide(scores, cameras)["passes"] is False  # the counts worsen: the first rule says no
    assert decide_tracker(scores, cameras)["passes"] is True
    lost = dict(still, **{"qf1_touches_v1:w1": _headline(0.84, 0.63, touch=0.40)})
    assert decide_tracker({"base": base, "still": lost}, cameras)["found_lost"] == ["qf1_touches_v1:w1"]


def test_benchmark_rule_bounds_totals_and_each_clip():
    from product_pipeline.research.still_lock_benchmark_decision import decide_benchmark, same_boxes

    def row(clip, base, cand):
        keys = ("visible_hits", "iou_0_25_hits", "non_visible_fp_frames")
        return {"clip": clip, "baseline": dict(zip(keys, base)), "candidate": dict(zip(keys, cand))}

    ok = {"per_clip": [row("a", (50, 10, 20), (49, 10, 22)), row("b", (40, 8, 30), (41, 7, 31))]}
    result = decide_benchmark(ok, reproduces=True)
    assert result["passes"] is True and result["total_delta"] == {
        "visible_hits": 0,
        "iou_0_25_hits": -1,
        "non_visible_fp_frames": 3,
    }
    assert decide_benchmark(ok, reproduces=False)["checks"]["1_baseline_reproduces"] is False
    # One clip losing 4 visible hits fails rule 3 even when the total is fine.
    one_bad = {"per_clip": [row("a", (50, 10, 20), (46, 10, 20)), row("b", (40, 8, 30), (43, 8, 30))]}
    bad = decide_benchmark(one_bad, reproduces=True)
    assert bad["checks"] == {"1_baseline_reproduces": True, "2_totals_within_bounds": True, "3_no_clip_worse": False}
    assert bad["clips_failing"] == {"a": ["visible hits -4"]}
    # Spread thinly, 6 more false sightings in total fails rule 2.
    spread = {"per_clip": [row(c, (10, 2, 5), (10, 2, 8)) for c in ("a", "b")]}
    assert decide_benchmark(spread, reproduces=True)["checks"]["2_totals_within_bounds"] is False
    box = {"image_id": 3, "bbox": [1.0, 2.0, 3.0, 4.0], "score": 0.91}
    assert same_boxes({"annotations": [box]}, {"annotations": [dict(box)]})
    assert not same_boxes({"annotations": [box]}, {"annotations": [dict(box, score=0.5)]})
