from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.team_detection import (
    _extract_torso_histogram,
    _sample_frame_indices,
)


def test_sample_frame_indices_evenly_spaced():
    indices = _sample_frame_indices(100, n_samples=5)
    assert len(indices) == 5
    assert indices[0] == 0
    assert indices[-1] == 80  # 4 * (100/5)


def test_sample_frame_indices_fewer_than_requested():
    indices = _sample_frame_indices(3, n_samples=10)
    assert indices == [0, 1, 2]


def test_sample_frame_indices_zero():
    assert _sample_frame_indices(0) == []


def test_torso_histogram_returns_normalized():
    # Create a synthetic red image
    crop = np.zeros((100, 50, 3), dtype=np.uint8)
    crop[:, :] = (0, 0, 200)  # BGR red

    hist = _extract_torso_histogram(crop, hue_bins=30)
    assert hist.shape == (30,)
    total = hist.sum()
    # Should be normalized (approximately 1.0, may be less due to masking)
    assert total <= 1.01


def test_torso_histogram_tiny_crop_returns_zeros():
    crop = np.zeros((2, 2, 3), dtype=np.uint8)
    hist = _extract_torso_histogram(crop, hue_bins=30)
    assert hist.shape == (30,)
    assert hist.sum() == 0.0
