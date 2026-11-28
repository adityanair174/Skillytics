"""phase2j dataset build: crops avoid resting objects, inpaint them when they cannot, and splits keep gaps whole."""

from __future__ import annotations

import random

import numpy as np
from product_pipeline.research.build_ball_phase2j_dataset import CROP, choose_crop, gap_groups, inpaint_spots


def test_crop_holds_the_ball_and_avoids_resting_spots_when_it_can():
    box = [900.0, 500.0, 910.0, 510.0]
    x0, y0, fill = choose_crop(box, [(200.0, 300.0)], (1920, 1080), random.Random(0))
    assert fill == []
    assert x0 + 40 <= box[0] and box[2] <= x0 + CROP - 40 and y0 + 40 <= box[1] and box[3] <= y0 + CROP - 40
    assert not (x0 - 15 <= 200 <= x0 + CROP + 15)  # the spot is outside the crop


def test_unavoidable_spots_are_returned_for_inpainting_but_never_the_ball_itself():
    box = [900.0, 500.0, 910.0, 510.0]
    spots = [(905.0, 200.0), (906.0, 506.0)]  # one straight above the ball, one on the ball (the ball at rest)
    x0, y0, fill = choose_crop(box, spots, (1920, 1080), random.Random(0))
    assert fill == [(905.0, 200.0)]


def test_inpainting_changes_only_around_the_spot():
    crop = np.full((CROP, CROP, 3), 90, np.uint8)
    crop[100:110, 100:110] = 255  # a bright object
    out = inpaint_spots(crop, [(105.0, 105.0)])
    assert out[105, 105].mean() < 150 and np.array_equal(out[500:, 500:], crop[500:, 500:])


def test_frames_of_one_gap_share_a_group():
    groups = gap_groups([("qf1_left", 100), ("qf1_left", 104), ("qf1_left", 400), ("qf2_left", 101)])
    assert groups[("qf1_left", 100)] == groups[("qf1_left", 104)]
    assert len({groups[("qf1_left", 100)], groups[("qf1_left", 400)], groups[("qf2_left", 101)]}) == 3
