"""Tests for velocity-limited EMA smoothing of rendered minimap positions."""

from __future__ import annotations

from product_pipeline.field_map_export import smooth_field_map_timeline


def _tl(positions):
    """positions: list of (aligned_idx, x, y) for a single gid=1."""
    return {
        "frames": [
            {"aligned_frame_index": i, "players": [{"global_player_id": 1, "x_m": x, "y_m": y}]}
            for (i, x, y) in positions
        ]
    }


def _xy(out, frame):
    p = out["frames"][frame]["players"][0]
    return p["x_m"], p["y_m"]


def test_velocity_limit_caps_a_teleport_jump():
    # A 2.8 m jump in one frame (~84 m/s) must be capped to <= max_speed/fps.
    tl = _tl([(0, 10.0, 10.0), (1, 12.8, 10.0)])
    out = smooth_field_map_timeline(tl, fps=30.0, max_speed_mps=10.0, alpha=1.0)
    x1, _ = _xy(out, 1)
    # max step at 30fps, 10 m/s = 0.333 m; with alpha=1 the clamped pos is reached
    assert x1 - 10.0 <= 0.34 + 1e-6
    assert x1 > 10.0  # still moves toward the target


def test_ema_suppresses_jitter():
    # Oscillating raw positions should produce a smoother (lower-variance) output.
    tl = _tl([(i, 10.0 + (0.3 if i % 2 else -0.3), 10.0) for i in range(10)])
    out = smooth_field_map_timeline(tl, fps=30.0, max_speed_mps=10.0, alpha=0.4)
    xs = [_xy(out, i)[0] for i in range(2, 10)]
    spread = max(xs) - min(xs)
    assert spread < 0.6  # raw spread is 0.6; smoothed must be tighter


def test_gap_resets_state_no_lag():
    # After a long gap, the smoother re-initialises at the true position (no drag).
    tl = _tl([(0, 10.0, 10.0), (1, 10.1, 10.0), (40, 30.0, 20.0)])
    out = smooth_field_map_timeline(tl, fps=30.0, max_speed_mps=10.0, reset_gap_frames=8)
    assert _xy(out, 2) == (30.0, 20.0)  # frame index 2 in output == aligned 40, reset


def test_raw_positions_preserved():
    tl = _tl([(0, 10.0, 10.0), (1, 15.0, 12.0)])
    out = smooth_field_map_timeline(tl, fps=30.0, max_speed_mps=10.0)
    p = out["frames"][1]["players"][0]
    assert p["x_m_raw"] == 15.0 and p["y_m_raw"] == 12.0
    assert p["x_m"] != 15.0  # smoothed differs from raw


def test_zero_lag_smoothing_calms_jitter_without_trailing() -> None:
    import numpy as np
    from product_pipeline.field_map_export import smooth_field_map_timeline

    rng = np.random.default_rng(7)
    # Standing player with 15 cm detection noise.
    frames = [
        {
            "aligned_frame_index": i,
            "players": [
                {"global_player_id": 1, "x_m": 10.0 + rng.normal(0, 0.15), "y_m": 8.0 + rng.normal(0, 0.15)},
                {"global_player_id": 2, "x_m": 5.0 + 0.1 * i, "y_m": 12.0},
            ],
        }
        for i in range(90)
    ]
    smoothed = smooth_field_map_timeline({"frames": frames}, fps=30.0, max_speed_mps=11.0, alpha=0.2, zero_lag=True)

    def steps(gid):
        xs = [
            (f["players"][0 if gid == 1 else 1]["x_m"], f["players"][0 if gid == 1 else 1]["y_m"])
            for f in smoothed["frames"]
        ]
        return [float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(xs, xs[1:])]

    raw_steps = [
        float(
            np.hypot(b["players"][0]["x_m"] - a["players"][0]["x_m"], b["players"][0]["y_m"] - a["players"][0]["y_m"])
        )
        for a, b in zip(frames, frames[1:])
    ]
    assert np.mean(steps(1)) < 0.35 * np.mean(raw_steps), "standing-player jitter must collapse"
    # Zero lag: the moving player's midpoint is unbiased.
    mid = smoothed["frames"][45]["players"][1]
    assert abs(mid["x_m"] - (5.0 + 0.1 * 45)) < 0.05
