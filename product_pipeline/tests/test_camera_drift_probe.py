from __future__ import annotations

import numpy as np

from product_pipeline.research import camera_drift_probe as probe

FPS = 30.0


def _pair(n: int = 6000, lag: int = -1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two cameras' cell motion: 12 shared cells (left 20-31 see what right 60-71 see, `lag` frames
    apart: right frame i + lag shows left frame i), noise elsewhere, and a keyframe pulse in every
    cell at the same frame numbers in both (every 30 frames, as the Pi's encoder does)."""
    rng = np.random.default_rng(seed)
    content = rng.exponential(1.0, size=(n + 64, 12)) * (rng.random((n + 64, 12)) < 0.15)
    left = rng.normal(0.0, 0.05, size=(n, 144))
    right = rng.normal(0.0, 0.05, size=(n, 144))
    left[:, 20:32] += content[32 : 32 + n]
    right[:, 60:72] += content[32 - lag : 32 - lag + n]  # right[j] = content[j - lag]
    for k in range(0, n, 30):
        left[k : k + 2] += 3.0
        right[k : k + 2] += 3.0
    return left, right


def test_finds_a_constant_lag_in_every_window() -> None:
    left, right = _pair(lag=-1)
    keys = np.arange(0, left.shape[0], 30)
    result = probe.analyze(left, right, FPS, keys, keys)
    lags = [w.lag_int for w in result["windows"]]
    assert lags and all(lag == -1 for lag in lags)
    summary = probe.summarize(result, FPS, left.shape[0], right.shape[0])
    assert summary["integer_lags_seen"] == [-1]
    assert abs(summary["drift_frames"]) < 0.2


def test_keyframe_pulses_are_masked_not_matched() -> None:
    # Flat cells (sky) pulse harder at keyframes than the frame's median, so removing the common
    # mode leaves a pulse there; with a lag search shorter than the keyframe interval (as at 10 fps)
    # it lines the cameras up by frame number. Masking the keyframes finds the content's lag.
    left, right = _pair(lag=-2)
    keys = np.arange(0, left.shape[0], 30)
    for k in keys:
        left[k : k + 2, :12] += 6.0
        right[k : k + 2, :12] += 6.0
    unmasked = probe.analyze(left, right, FPS, max_lag_s=0.5)
    masked = probe.analyze(left, right, FPS, keys, keys, max_lag_s=0.5)
    assert all(w.lag_int == 0 for w in unmasked["windows"])
    assert all(w.lag_int == -2 for w in masked["windows"])


def test_sees_frames_one_camera_dropped() -> None:
    left, right = _pair(n=9000, lag=0)
    keys = np.arange(0, left.shape[0], 30)
    left = probe.mask_keyframes(left, keys)
    right = probe.mask_keyframes(right, keys)
    right = probe.inject_drop(right, at_frame=4500, count=3)  # right loses 3 frames at 150 s
    result = probe.analyze(left, right, FPS, window_s=30.0, hop_s=30.0)
    by_window = {w.start: w.lag_int for w in result["windows"]}
    assert all(lag == 0 for start, lag in by_window.items() if start + 900 <= 4500)
    assert all(lag == -3 for start, lag in by_window.items() if start >= 4500)


def test_mask_keyframes_interpolates_the_keyframe_and_the_frame_after() -> None:
    motion = np.arange(10, dtype=float)[:, None].repeat(2, axis=1)
    motion[4:6] = 50.0
    out = probe.mask_keyframes(motion, [4])
    assert np.allclose(out[:, 0], np.arange(10))
