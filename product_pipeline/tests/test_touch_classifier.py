"""Touch classifier (research): the numpy logistic regression and how scored candidates become touches."""

from __future__ import annotations

import numpy as np
from product_pipeline.research.touch_classifier import decide, fit_logreg


def test_logistic_regression_separates_a_learnable_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.2 * rng.normal(size=400) > 0).astype(float)
    predict, w = fit_logreg(X, y)
    assert np.isfinite(w).all()
    assert abs(w[1]) > 3 * max(abs(w[2]), abs(w[3]))  # the informative feature carries the weight
    assert ((predict(X) > 0.5) == (y > 0.5)).mean() > 0.9


def row(frame, player, team="team_a"):
    return {
        "frame": frame,
        "player_id": player,
        "team_id": team,
        "player_xy_m": [20.0, 13.0],
        "ball_xy_m": [20.0, 13.0],
    }


def test_decide_keeps_the_most_likely_candidate_nearby_and_drops_the_same_players_next():
    rows = [row(100, 1), row(104, 2), row(150, 2), row(155, 2), row(200, 3)]
    prob = np.array([0.4, 0.9, 0.8, 0.7, 0.1])
    touches = decide(rows, prob, threshold=0.3, nms_frames=8, spell_s=0.25)
    # 100 and 104 are one contact: player 2's (0.9) wins. 150 and 155 also: the earlier, likelier one stays.
    # Player 2 again at 150, 46 frames after 104, is a new touch; 200 is under the threshold.
    assert [(t["aligned_frame_index"], t["player_id"]) for t in touches] == [(104, 2), (150, 2)]
