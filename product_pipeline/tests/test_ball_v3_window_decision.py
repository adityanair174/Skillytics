from __future__ import annotations

import pytest
from product_pipeline.research.ball_sweep_budget import T4_CALL_MS
from product_pipeline.research.ball_v3_window_decision import (
    V2_TRACES,
    V3_TRACES,
    call_ms,
    decide_r4,
    decide_r5,
    f1,
    price_v2,
    price_v3,
    tables,
    window_top_spot,
)


def _track(spot_frames: range, window: tuple, moving_frames: range = range(0)) -> dict:
    frames = []
    for f in range(window[1]):
        row = {"frame_index": f, "ball_detected": False}
        if f in spot_frames:
            row = {"frame_index": f, "ball_detected": True, "center_px": [271.0, 618.0]}
        elif f in moving_frames:
            row = {"frame_index": f, "ball_detected": True, "center_px": [400.0 + 9 * f, 300.0]}
        frames.append(row)
    return {"test": {"window_start": window[0], "end_frame": window[1]}, "frames": frames}


def test_top_spot_share_counts_only_the_window_over_its_frames() -> None:
    # 100 sightings on the spare ball, half of them in the warm-up before the window.
    stats = window_top_spot(_track(range(50, 150), (100, 200), moving_frames=range(150, 200)))
    assert stats["window_frames"] == 100
    assert stats["top_spot_frames"] == 50
    assert stats["ball_frames"] == 100
    assert stats["share"] == pytest.approx(0.5)


def _all_clips(share: float) -> dict:
    clips = [f"qf2_w{w}_{c}" for w in (1, 2, 3) for c in ("left", "right")]
    clips += [f"qf2x_w{w}_right" for w in (1, 2)] + [f"qf1_w{w}_{c}" for w in (1, 2) for c in ("left", "right")]
    return {c: {"share": share} for c in clips}


def test_r4_lines_strict_for_the_report_inclusive_for_qf1_and_left_camera_not_judged() -> None:
    v3 = _all_clips(0.05)
    assert decide_r4(v3, {})["passes"]
    v3["qf1_w2_left"] = {"share": 0.10}  # at most 10%: passes
    v3["qf2_w1_left"] = {"share": 0.90}  # QF-2's left camera is reported, not judged
    assert decide_r4(v3, {})["passes"]
    v3["qf2x_w2_right"] = {"share": 0.25}  # the report withholds at its line: fails
    result = decide_r4(v3, {})
    assert not result["passes"] and result["failures"] == ["qf2x_w2_right"]
    v3["qf2x_w2_right"] = {"share": 0.24}
    v3["qf1_w1_right"] = {"share": 0.101}
    assert decide_r4(v3, {})["failures"] == ["qf1_w1_right"]


def test_r4_fails_when_a_clip_is_missing() -> None:
    v3 = _all_clips(0.0)
    del v3["qf2x_w1_right"]
    result = decide_r4(v3, {})
    assert not result["passes"] and result["missing"] == ["qf2x_w1_right"]


def _headline(found: float, real: float, labelled: int = 100, run: int = 100) -> dict:
    return {"found": found, "real": real, "labelled": labelled, "run": run}


def test_r5_pooled_f1_and_the_window_slack() -> None:
    windows = [f"w{i}" for i in range(5)]
    base = {w: _headline(0.70, 0.60) for w in windows}
    v3 = {w: _headline(0.75, 0.60) for w in windows}
    v3["w0"] = _headline(0.67, 0.585)  # F1 0.6246 vs 0.6462: 0.0216 below
    result = decide_r5({"base": base, "v3": v3})
    assert result["worse_than_slack"] == ["w0"] and not result["passes"]
    v3["w0"] = _headline(0.68, 0.59)  # 0.0144 below: inside the slack
    result = decide_r5({"base": base, "v3": v3})
    assert result["passes"]
    assert result["pooled"]["v3"]["f1"] > result["pooled"]["v2"]["f1"]
    assert f1(0.0, 0.0) == 0.0 and f1(None, 0.5) is None


def test_r5_needs_all_five_windows() -> None:
    base = {f"w{i}": _headline(0.7, 0.6) for i in range(4)}
    assert not decide_r5({"base": base, "v3": dict(base)})["passes"]


def test_calls_are_priced_at_the_trace_they_run_in() -> None:
    table = {1: 10.0, 2: 17.0, 4: 32.0, 8: 61.0, 16: 118.0, 24: 178.0, 32: 236.0}
    assert call_ms(0, table, V3_TRACES) == 0.0
    assert call_ms(1, table, V3_TRACES) == 10.0
    assert call_ms(3, table, V3_TRACES) == 32.0  # padded to the 4-image trace
    assert call_ms(5, table, V3_TRACES) == 61.0
    assert call_ms(33, table, V3_TRACES) == 236.0 + 10.0  # a lone leftover crop: the single-crop model
    assert call_ms(3, table, V2_TRACES) == 61.0  # V2 has no small traces
    frame = {"crops": [[0, 0, 1, 1, 2.0, "p"]] * 5 + [[0, 0, 1, 1, 2.6, "k"]] * 2}
    total, frames = price_v3([frame, frame], table, proposer_ms=3.0)
    assert frames == 2 and total == pytest.approx(2 * (61.0 + 17.0 + 3.0))
    assert price_v2([{"tiles": 1}, {"tiles": 23}], table) == pytest.approx(10.0 + 178.0)


def test_small_traces_join_the_method_table_scaled_by_the_eight_image_time() -> None:
    timing = {
        "detect_batch": {
            str(n): {"median_ms": ms} for n, ms in {1: 12, 2: 20, 4: 36, 8: 70, 16: 130, 24: 190, 32: 250}.items()
        }
    }
    t = tables(timing)
    assert t["session"][2] == 20 and t["session"][32] == 250
    method = t["method_plus_small"]
    assert method[8] == T4_CALL_MS[8] and method[2] == pytest.approx(20 * 61 / 70, abs=0.01)
    assert method[4] == pytest.approx(36 * 61 / 70, abs=0.01)
