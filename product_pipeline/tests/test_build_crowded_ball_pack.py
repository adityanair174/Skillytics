"""Crowded ball-lost moments for the ball labelling pack."""

from __future__ import annotations

from product_pipeline.research.build_crowded_ball_pack import crowded_gaps, excluded, sample_offsets


def track(pattern):
    """'D' = a detection, '.' = no detection; frame_index = position."""
    return [
        {"frame_index": i, "ball_detected": c == "D", "source": "detection" if c == "D" else None, "ball_xy_m": [1, 1]}
        for i, c in enumerate(pattern)
    ]


def test_gaps_start_right_after_a_detection_end_with_one_and_need_players_near():
    t = track("DD" + "." * 8 + "D" + "." * 3 + "D" + "." * 6)
    gaps = crowded_gaps(t, lambda detection: 2, min_gap=5, max_gap=90)
    # The 3-frame gap is too short and the last gap never ends in a detection.
    assert gaps == [{"start": 2, "length": 8, "seen": 1, "near": 2}]
    assert crowded_gaps(t, lambda detection: None, min_gap=5, max_gap=90) == []  # nobody near


def test_frames_are_sampled_inside_the_gap_and_held_out_windows_are_kept_out():
    assert sample_offsets(8) == [2, 4, 5]
    assert sample_offsets(5) == [2]
    assert sample_offsets(30, per_gap=2) == [2, 15]
    assert excluded(5300, [(5400, 14400)], margin=150)
    assert not excluded(5200, [(5400, 14400)], margin=150)
