"""Ball tracker V3, Stages 2-3 (ball_v3/solver.py) on synthetic slices."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
from product_pipeline.ball_v3.solver import (
    Detection,
    SolverSettings,
    Tracklet,
    best_path,
    solve,
    tracklet_reward,
    transition_cost,
)

FPS = 30.0


def _slice(n: int, *objects) -> dict:
    """objects: callables frame -> candidate row [x, y, w, h, score, motion, source] or None."""
    frames = []
    for f in range(n):
        rows = [row for row in (obj(f) for obj in objects) if row is not None]
        frames.append({"f": f, "c": rows})
    return {"fps": FPS, "width": 1920, "height": 1080, "frames": frames}


def spare_ball(f):
    return [100.0 + 0.3 * np.sin(f), 900.0, 10.0, 10.0, 0.8, 0.5, "k"]


def moving_ball(start, end, hidden=()):
    def at(f):
        if not (start <= f <= end) or any(a <= f <= b for a, b in hidden):
            return None
        return [500.0 + 3.0 * (f - start), 300.0 + 1.0 * (f - start), 12.0, 12.0, 0.6, 8.0, "p"]

    return at


def reported(out):
    return {fr["frame_index"]: fr for fr in out["frames"] if "x" in fr}


def test_a_spare_ball_that_never_moves_is_never_the_ball() -> None:
    out = solve(_slice(600, spare_ball, moving_ball(0, 599, hidden=[(200, 260)])))
    seen = reported(out)
    assert all(abs(fr["x"] - 100.0) > 50 for fr in seen.values())  # never the spare ball
    assert all(f in seen for f in range(0, 200)) and all(f in seen for f in range(261, 600))
    assert not any(f in seen for f in range(201, 260))  # the match ball hidden: no ball, not the spare one
    assert out["static_clusters"] and not out["static_clusters"][0]["launched"]


def test_a_resting_ball_that_is_kicked_is_the_ball_while_it_rests() -> None:
    def kicked_after_rest(f):
        if f <= 400:
            return [400.0, 400.0, 12.0, 12.0, 0.5, 0.3, "k"]
        return [400.0 + 6.0 * (f - 400), 400.0 - 2.0 * (f - 400), 12.0, 12.0, 0.6, 9.0, "p"]

    out = solve(_slice(600, kicked_after_rest))
    seen = reported(out)
    assert all(f in seen for f in range(600))
    assert out["static_clusters"][0]["launched"]


def test_a_stray_sighting_at_the_spot_long_after_the_kick_does_not_hide_the_kick() -> None:
    """QF-2 cam0 780 s: the ball rests 0-473 and is carried off by its own tracklet; one stray candidate at
    the spot at frame 2104 used to stretch the rest past the kick, so the kick was never looked at."""

    def ball(f):
        if f <= 470:
            return [530.0, 360.0, 13.0, 13.0, 0.9, 0.2, "k"]
        if f <= 620:
            return [530.0 + 5.0 * (f - 470), 360.0 + 1.0 * (f - 470), 13.0, 13.0, 0.7, 9.0, "p"]
        return None

    stray = lambda f: [531.0, 359.0, 13.0, 13.0, 0.5, 0.1, "g"] if f == 2100 else None  # noqa: E731
    out = solve(_slice(2200, ball, stray))
    seen = reported(out)
    assert all(f in seen for f in range(0, 621))
    rests = [c for c in out["static_clusters"] if c["first"] == 0]
    assert rests and rests[0]["launched"] and rests[0]["last"] < 500


def test_a_ball_that_rolls_to_a_stop_is_the_ball_while_it_rests() -> None:
    """QF-2 cam0 2191-2520: the ball rolls in and stops, and is still there when the slice ends."""

    def ball(f):
        if f < 100:
            return [800.0 - 5.0 * f, 400.0, 12.0, 12.0, 0.7, 9.0, "p"]
        return [300.0, 400.0, 12.0, 12.0, 0.6, 0.2, "k"]

    out = solve(_slice(700, ball))
    seen = reported(out)
    assert all(f in seen for f in range(700))
    assert out["static_clusters"][0]["arrived"] and not out["static_clusters"][0]["launched"]


def test_a_ball_passing_a_spare_ball_does_not_make_the_spare_ball_the_ball() -> None:
    """The moving ball passes over the spare ball mid-rest; the spare ball stays and its rest goes on."""

    def passing(f):
        return [100.0 + 4.0 * (f - 200), 900.0, 12.0, 12.0, 0.6, 9.0, "p"] if 180 <= f <= 330 else None

    out = solve(_slice(600, spare_ball, passing))
    rests = out["static_clusters"]
    assert rests and not any(c["match_ball"] for c in rests)
    seen = reported(out)
    assert not any(abs(fr["x"] - 100.0) < 8 and fr["frame_index"] < 170 for fr in seen.values())


def test_a_run_split_into_overlapping_tracklets_is_followed_through() -> None:
    """jan19_g2_cam1 301-626: a duplicate sighting split the ball's run into two tracklets that overlap by
    two frames; the path could only keep one of them."""
    a = Tracklet(0, [Detection(f, 100.0 + 2 * f, 300.0, 6.0, 6.0, 0.6, 5.0, "p") for f in range(0, 120)])
    b = Tracklet(1, [Detection(f, 100.0 + 2 * f + 1, 300.0, 6.0, 6.0, 0.6, 5.0, "p") for f in range(118, 300)])
    path, links = best_path([a, b], FPS, SolverSettings())
    assert path == [0, 1] and links == [False, True]
    frames = [{"f": f, "c": [[100.0 + 2 * f, 300.0, 6, 6, 0.6, 5.0, "p"]] if f < 120 else []} for f in range(300)]
    for f in range(118, 300):
        frames[f]["c"].append([100.0 + 2 * f + 1, 300.0, 6, 6, 0.6, 5.0, "p"])
    seen = reported(solve({"fps": FPS, "frames": frames}))
    assert all(f in seen for f in range(300))


def test_a_kick_that_blurs_the_ball_still_launches_the_rest() -> None:
    """anchor_jan19_cam1 457-713: a small ball rests, is kicked, and is next seen 180 px away 13 frames
    later, heading away; the rest was the match ball."""

    def ball(f):
        if f <= 300:
            return [600.0, 400.0, 5.0, 5.0, 0.55, 0.2, "k"]
        if 313 <= f <= 330:
            return [600.0 + 14.0 * (f - 300), 400.0 + 6.0 * (f - 300), 5.0, 5.0, 0.4, 9.0, "p"]
        return None

    out = solve(_slice(400, ball))
    assert out["static_clusters"][0]["launched"]
    assert all(f in reported(out) for f in range(0, 301))


def test_a_ball_moving_off_past_a_spare_ball_after_it_is_hidden_does_not_launch_it() -> None:
    """The spare ball's rest ends because a player stands on it; a ball nearby heading towards the spot,
    not away from it, does not launch it."""
    spare = lambda f: [600.0, 400.0, 5.0, 5.0, 0.55, 0.2, "k"] if f <= 300 else None  # noqa: E731
    towards = lambda f: [800.0 - 8.0 * (f - 305), 400.0, 5.0, 5.0, 0.5, 9.0, "p"] if 305 <= f <= 320 else None  # noqa: E731
    out = solve(_slice(400, spare, towards))
    assert not out["static_clusters"][0]["match_ball"]


def test_a_still_or_faint_or_odd_sized_tracklet_far_off_does_not_launch_a_rest() -> None:
    """night_cam1: a glare spot was marked 'arrived' by a 12-frame tracklet 1458 px away that moved 2 px.
    Far off, only a moving, ball-scoring tracklet of the resting object's size counts."""
    glare = lambda f: [1857.0, 427.0, 6.0, 6.0, 0.25, 0.1, "g"] if 30 <= f <= 600 else None  # noqa: E731
    still = lambda f: [400.0 + 0.1 * f, 95.0, 24.0, 24.0, 0.5, 0.2, "g"] if f <= 11 else None  # noqa: E731
    faint = lambda f: [1700.0 + 9.0 * (f - 600), 427.0, 6.0, 6.0, 0.12, 5.0, "p"] if 605 <= f <= 615 else None  # noqa: E731
    big = lambda f: [1700.0 + 9.0 * (f - 600), 600.0, 30.0, 30.0, 0.6, 5.0, "p"] if 605 <= f <= 615 else None  # noqa: E731
    out = solve(_slice(700, glare, still, faint, big))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 1857) < 5]
    assert rests and not rests[0]["match_ball"]


def test_a_spare_ball_hidden_for_a_moment_is_not_made_the_ball_by_a_ball_heading_its_way() -> None:
    """QF-2 right 14188-14310 (Colab window test, 13 Dec): the spare ball by the motorbikes is hidden for
    4 s while the match ball is played towards it and lost from view 125 px short; that used to count as
    the ball arriving, and the spare ball was the ball for the next two minutes."""
    spare = lambda f: [300.0, 600.0, 9.0, 9.0, 0.8, 0.1, "g"] if f <= 400 or f >= 521 else None  # noqa: E731

    def towards(f):
        return [545.0 - 8.0 * (f - 490), 470.0 + 4.0 * (f - 490), 9.0, 9.0, 0.7, 9.0, "p"] if 490 <= f <= 505 else None

    played = lambda f: [1000.0 + 3.0 * (f - 700), 300.0, 9.0, 9.0, 0.6, 9.0, "p"] if 700 <= f <= 900 else None  # noqa: E731
    out = solve(_slice(1200, spare, towards, played))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 300) < 5]
    assert len(rests) == 2 and not any(c["match_ball"] for c in rests)
    seen = reported(out)
    assert not any(abs(fr["x"] - 300.0) < 8 for fr in seen.values())
    assert all(f in seen for f in range(700, 901))


def test_a_ball_hidden_for_a_moment_while_resting_is_the_ball_before_and_after() -> None:
    """A player stands in front of the resting ball for under static_resume_s, then it is kicked: both
    halves of the stay are the ball, not only the half the kick ended."""

    def ball(f):
        if f <= 400 or 481 <= f <= 800:
            return [400.0, 400.0, 12.0, 12.0, 0.6, 0.2, "k"]
        if 800 < f <= 860:
            return [400.0 + 6.0 * (f - 800), 400.0, 12.0, 12.0, 0.6, 9.0, "p"]
        return None

    out = solve(_slice(900, ball))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 400) < 5]
    assert len(rests) == 2 and all(c["launched"] for c in rests)
    seen = reported(out)
    assert all(f in seen for f in list(range(0, 401)) + list(range(481, 861)))


def test_a_small_far_ball_that_rolls_a_little_into_a_rest_and_out_is_the_ball() -> None:
    """anchor_jan19_cam1 420-705: a 4-5 px ball at the far side rolls about 5 widths (21 px) to a stop and
    later about 5 widths away; a fixed 8 px on top of 4 widths used to ask a small ball to move further."""

    def ball(f):
        if f <= 40:
            return [1206.0 + 21.0 * f / 40.0, 385.0, 4.5, 4.5, 0.5, 2.0, "p"]
        if f <= 340:
            return [1227.0, 385.0, 4.5, 4.5, 0.5, 0.2, "k"]
        if f <= 360:
            return [1227.0 + 23.0 * (f - 340) / 20.0, 385.0, 4.5, 4.5, 0.5, 2.0, "p"]
        return None

    out = solve(_slice(400, ball))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 1227) < 8]
    assert rests and rests[0]["match_ball"]
    assert all(f in reported(out) for f in range(0, 361))


def test_a_faint_blip_beside_a_long_rest_does_not_make_it_the_ball() -> None:
    """QF-1 right (Colab window test): a faint 7-frame blip (mean score 0.24) starting beside an object
    resting for minutes is not the object leaving."""
    rest = lambda f: [1712.0, 297.0, 7.0, 7.0, 0.6, 0.1, "g"] if f <= 700 or 790 <= f <= 1500 else None  # noqa: E731
    blip = lambda f: [1727.0 + 1.2 * (f - 1505), 294.0, 5.0, 5.0, 0.24, 2.0, "p"] if 1505 <= f <= 1511 else None  # noqa: E731
    out = solve(_slice(1600, rest, blip))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 1712) < 5]
    assert rests and not any(c["match_ball"] for c in rests)
    assert not any(abs(fr["x"] - 1712.0) < 8 for fr in reported(out).values())


def _rolls_in_and_rests(f):
    """The match ball rolls in (seen moving), rests at (1590, 588) for 7 s and is never seen leaving."""
    if f <= 40:
        return [1400.0 + 190.0 * f / 40.0, 588.0, 10.0, 10.0, 0.6, 9.0, "p"]
    if f <= 250:
        return [1590.0, 588.0, 10.0, 10.0, 0.5, 0.2, "k"]
    return None


def test_a_resting_ball_nudged_a_short_way_is_the_ball_where_it_rests_again() -> None:
    """jan19_g3_cam1 1021-1340 (round 2's fresh clip, now spent): a player stands over the resting ball and
    rolls it 23 px (about 2.3 widths, under the launch distance) to a new spot, where it rests until the slice
    ends. Neither a launch nor an arrival was seen, so it used to be judged a spare ball and dropped."""

    def nudged(f):
        if 272 <= f <= 279:
            return [1573.0 - 10.0 * (f - 272) / 8.0, 585.0 - 6.0 * (f - 272) / 8.0, 10.0, 10.0, 0.6, 5.0, "p"]
        if f >= 280:
            return [1563.0, 579.0, 10.0, 10.0, 0.5, 0.2, "k"]
        return None

    out = solve(_slice(600, _rolls_in_and_rests, nudged))
    second = [c for c in out["static_clusters"] if abs(c["x"] - 1563) < 5]
    assert second and second[0]["nudged"] and second[0]["match_ball"]
    assert all(f in reported(out) for f in range(280, 600))


def test_a_second_ball_lying_still_for_a_few_seconds_is_not_followed() -> None:
    """jan19_g3 both cameras 814-1009 (round 2, spent): during a stoppage a second ball lies still for 6.5 s,
    sharper than the resting match ball; under the old 8-s minimum it was never a rest, so it was followed."""
    other = lambda f: [1135.0, 460.0, 8.0, 8.0, 0.67, 0.1, "g"] if 200 <= f <= 395 else None  # noqa: E731

    def match_ball(f):
        if f <= 40:
            return [1400.0 + 190.0 * f / 40.0, 588.0, 10.0, 10.0, 0.6, 9.0, "p"]
        return [1590.0, 588.0, 10.0, 10.0, 0.4, 0.2, "k"]

    out = solve(_slice(600, other, match_ball))
    seen = reported(out)
    assert not any(abs(fr["x"] - 1135.0) < 8 for fr in seen.values())
    assert all(f in seen and abs(seen[f]["x"] - 1590.0) < 8 for f in range(200, 396))


def test_a_spare_ball_appearing_near_a_spot_the_ball_was_kicked_from_is_not_nudged() -> None:
    """The match ball rests and is kicked away (launched); a spare ball then appears 2 widths from the spot.
    The ball left by a kick, so that is a different object."""

    def kicked(f):
        if f <= 40:
            return [1400.0 + 190.0 * f / 40.0, 588.0, 10.0, 10.0, 0.6, 9.0, "p"]
        if f <= 250:
            return [1590.0, 588.0, 10.0, 10.0, 0.5, 0.2, "k"]
        if f <= 300:
            return [1590.0 - 8.0 * (f - 250), 588.0 - 3.0 * (f - 250), 10.0, 10.0, 0.6, 9.0, "p"]
        return None

    spare = lambda f: [1570.0, 588.0, 10.0, 10.0, 0.7, 0.1, "g"] if f >= 320 else None  # noqa: E731
    out = solve(_slice(700, kicked, spare))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 1570) < 5]
    assert rests and not rests[0]["match_ball"]
    assert not any(abs(fr["x"] - 1570.0) < 6 and fr["frame_index"] >= 320 for fr in reported(out).values())


def test_a_spare_ball_put_down_beside_the_resting_ball_is_not_nudged() -> None:
    """A spare ball is put down 2 widths from the resting match ball while it rests, and stays: the two rests
    overlap in time, so the spare ball is not the match ball moved."""
    spare = lambda f: [1570.0, 588.0, 10.0, 10.0, 0.7, 0.1, "g"] if f >= 100 else None  # noqa: E731
    out = solve(_slice(600, spare, _rolls_in_and_rests))
    rests = [c for c in out["static_clusters"] if abs(c["x"] - 1570) < 5]
    assert rests and not rests[0]["match_ball"]


def test_an_isolated_blip_is_not_reported() -> None:
    blip = lambda f: [1500.0, 200.0, 10.0, 10.0, 0.9, 5.0, "p"] if f == 100 else None  # noqa: E731
    seen = reported(solve(_slice(300, blip, moving_ball(0, 299, hidden=[(90, 110)]))))
    assert 100 not in seen and 50 in seen and 200 in seen


def test_the_ball_cannot_teleport_and_a_gap_costs_by_its_length() -> None:
    s = SolverSettings()
    a = Tracklet(0, [Detection(f, 100.0 + f, 500.0, 10.0, 10.0, 0.6, 5.0, "p") for f in range(0, 20)])
    near = Tracklet(1, [Detection(f, 125.0 + f, 500.0, 10.0, 10.0, 0.6, 5.0, "p") for f in range(25, 40)])
    far = Tracklet(2, [Detection(f, 1500.0, 500.0, 10.0, 10.0, 0.6, 5.0, "p") for f in range(22, 40)])
    assert transition_cost(a, far, FPS, s) is None  # 139 ball widths in 3 frames
    assert transition_cost(a, near, FPS, s) == pytest.approx(s.gap_cost_per_frame * 6 + s.jump_cost * 3.1 / np.sqrt(6))
    late = Tracklet(3, [Detection(f, 130.0, 500.0, 10.0, 10.0, 0.6, 5.0, "p") for f in range(200, 210)])
    assert transition_cost(a, late, FPS, s) is None  # 6 s: beyond max_link_gap_s


def test_short_gaps_are_filled_as_predictions_and_long_ones_are_not() -> None:
    seen = reported(solve(_slice(200, moving_ball(0, 199, hidden=[(50, 52), (120, 140)]))))
    assert [seen[f]["source"] for f in (50, 51, 52)] == ["prediction"] * 3
    assert seen[51]["x"] == pytest.approx(500.0 + 3.0 * 51)
    assert not any(f in seen for f in range(120, 141))


def _tail(a, b, s):
    """The reward of a's sightings that b takes over (from b's start on)."""
    return sum(s.score_weight * (d.score - s.score_threshold) for d in a.dets if d.frame >= b.start)


def _path_total(tracklets, path, links, s):
    total = 0.0
    for n, (i, linked) in enumerate(zip(path, links)):
        total += tracklet_reward(tracklets[i], s)
        if linked:
            a = tracklets[path[n - 1]]
            total -= transition_cost(a, tracklets[i], FPS, s) + _tail(a, tracklets[i], s)
        else:
            total -= s.restart_cost
    return total


def test_the_dp_finds_the_best_path() -> None:
    rng = random.Random(7)
    s = SolverSettings()
    for _ in range(60):
        tracklets = []
        for i in range(rng.randint(1, 7)):
            start = rng.randint(0, 120)
            length = rng.randint(1, 30)
            x0, y0, score = rng.uniform(0, 400), rng.uniform(0, 400), rng.uniform(0.2, 0.9)
            dets = [
                Detection(f, x0 + 2.0 * (f - start), y0, 10.0, 10.0, score, 3.0, "p")
                for f in range(start, start + length)
            ]
            tracklets.append(Tracklet(i, dets))
        path, links = best_path(tracklets, FPS, s)
        got = _path_total(tracklets, path, links, s) if path else 0.0
        best = 0.0
        order = sorted(range(len(tracklets)), key=lambda i: (tracklets[i].start, tracklets[i].end))
        for r in range(1, len(order) + 1):
            for subset in itertools.combinations(order, r):
                total = tracklet_reward(tracklets[subset[0]], s) - s.restart_cost
                for a, b in zip(subset, subset[1:]):
                    ta, tb = tracklets[a], tracklets[b]
                    cost = transition_cost(ta, tb, FPS, s)
                    if ta.end >= tb.start:  # overlapping: only a handover joins them
                        if cost is None:
                            total = -np.inf
                            break
                        step = cost + _tail(ta, tb, s)
                    else:
                        step = s.restart_cost if cost is None else min(cost, s.restart_cost)
                    total += tracklet_reward(tb, s) - step
                best = max(best, total)
        assert got == pytest.approx(best, abs=1e-9)
