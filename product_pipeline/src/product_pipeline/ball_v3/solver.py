"""Stages 2-3 of ball tracker V3: from a slice's candidates (Stage 1) to one ball path, chosen with the
whole slice in view.

1. **Tracklets.** Candidates are linked frame to frame (gaps up to `link_max_gap` frames) by optimal
   assignment against each tracklet's predicted position. A tracklet is one object's short, unambiguous
   run; a kick or a deflection ends one and starts another.
2. **Rests.** Candidates that sit at one spot (within `static_radius_px`) form a rest: one unbroken stay
   there (no gap over `static_split_s`) of at least `static_min_s` seconds, seen on at least
   `static_min_duty` of its frames. A spare ball, a cone or a bag rests; so does the match ball before a
   kick-off, a free kick or a goal kick. A rest is the match ball when a tracklet carries the object away
   from the spot as the rest ends ("launched") or brought it there, moving, as the rest began ("arrived");
   its sightings are then kept like any other. Sightings in any other rest cost `static_penalty` each.
   Rests are split in time, so a stray sighting at the spot long after a kick cannot hide the kick. Rests
   at one spot no more than `static_resume_s` apart are one stay, broken only by something passing in
   front: the object can arrive only at the stay's start and leave only at its end, and the whole stay
   is the match ball or none of it is. The distance that counts as leaving or arriving is
   `launch_min_disp_bw` ball widths (at least `static_radius_px`), so a small, far ball's short roll
   counts the same as a near one's. A stay that begins soon after a stay of the match ball ended, close
   by and never seen leaving, is the match ball nudged a short way ("nudged"). `static_min_s` is short
   enough that a second ball lying on the pitch for a few seconds is a rest, not a ball to follow.
3. **One path.** The tracklets, in time order, form a graph: each can follow an earlier one that ended
   before it started. A tracklet earns its detections' scores above `score_threshold`, plus a bonus for
   moving; following another costs a little per frame of gap and more for an unlikely jump, and is not
   allowed beyond the ball's top speed, measured in ball widths per frame (about 4.5 for a 30 m/s ball
   at 30 fps, whatever the distance, so no calibration is needed). One object's run can come out as two
   tracklets that overlap by a frame or two (a duplicate sighting splits it): the later one may take
   over from the earlier one's last sighting before it starts, and the earlier one's tail is dropped.
   Starting afresh costs
   `restart_cost`. Frames on no chosen tracklet have no ball. Dynamic programming finds the best path
   exactly.
4. Short gaps inside a chosen path (up to `fill_max_gap` frames) are filled by interpolation, reported
   as predictions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

SOLVER_VERSION = "ball_v3_solver/1.4.0"


@dataclass(frozen=True)
class SolverSettings:
    # tracklets
    link_max_gap: int = 3
    link_gate_bw: float = 2.5  # ball widths allowed from the prediction, plus link_gate_bw_per_frame per gap frame
    link_gate_bw_per_frame: float = 1.5
    min_width_px: float = 4.0
    # static clusters
    static_radius_px: float = 8.0
    static_min_s: float = 5.0
    static_min_duty: float = 0.15
    static_split_s: float = 2.0  # a longer absence from the spot ends the rest
    static_resume_s: float = 10.0  # rests at one spot this close in time are one stay (something passed in front)
    launch_window_frames: int = 20
    launch_min_disp_bw: float = 4.0
    static_penalty: float = 1.0
    # rewards and costs
    score_threshold: float = 0.30
    score_weight: float = 1.0
    move_bonus_per_bw: float = 0.05
    move_bonus_cap_bw: float = 20.0
    max_speed_bw_per_frame: float = 6.0
    jump_slack_bw: float = 3.0
    gap_cost_per_frame: float = 0.01
    jump_cost: float = 0.05
    max_link_gap_s: float = 4.0
    link_overlap_max: int = 5  # a tracklet may take over from one that ends up to this many frames after it starts
    restart_cost: float = 1.5
    # output
    fill_max_gap: int = 3


@dataclass
class Detection:
    frame: int
    x: float
    y: float
    w: float
    h: float
    score: float
    motion: float
    source: str
    static: bool = False


@dataclass
class Tracklet:
    index: int
    dets: List[Detection] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.dets[0].frame

    @property
    def end(self) -> int:
        return self.dets[-1].frame

    def width(self, at_end: bool) -> float:
        part = self.dets[-3:] if at_end else self.dets[:3]
        return float(np.median([max(d.w, d.h) for d in part]))

    def velocity(self) -> np.ndarray:
        if len(self.dets) < 2:
            return np.zeros(2)
        a, b = self.dets[-2], self.dets[-1]
        return np.array([b.x - a.x, b.y - a.y]) / max(1, b.frame - a.frame)

    def displacement(self) -> float:
        xs = np.array([[d.x, d.y] for d in self.dets])
        return float(np.max(np.hypot(*(xs - xs[0]).T))) if len(xs) > 1 else 0.0


def _detections(frames: Sequence[Dict[str, Any]]) -> List[List[Detection]]:
    out = []
    for fr in frames:
        out.append([Detection(int(fr["f"]), c[0], c[1], c[2], c[3], c[4], c[5], c[6]) for c in fr.get("c", [])])
    return out


def build_tracklets(per_frame: List[List[Detection]], s: SolverSettings) -> List[Tracklet]:
    tracklets: List[Tracklet] = []
    active: List[Tracklet] = []
    for dets in per_frame:
        if not dets:
            continue
        t = dets[0].frame
        active = [tr for tr in active if t - tr.end <= s.link_max_gap]
        cost = np.full((len(active), len(dets)), np.inf)
        for i, tr in enumerate(active):
            dt = t - tr.end
            pred = np.array([tr.dets[-1].x, tr.dets[-1].y]) + tr.velocity() * dt
            w = max(s.min_width_px, tr.width(at_end=True))
            gate = w * (s.link_gate_bw + s.link_gate_bw_per_frame * dt)
            for j, d in enumerate(dets):
                dist = float(np.hypot(d.x - pred[0], d.y - pred[1]))
                if dist <= gate:
                    cost[i, j] = dist / gate
        matched = set()
        if active:
            finite = np.where(np.isfinite(cost), cost, 1e6)
            rows, cols = linear_sum_assignment(finite)
            for i, j in zip(rows, cols):
                if np.isfinite(cost[i, j]):
                    active[i].dets.append(dets[j])
                    matched.add(j)
        for j, d in enumerate(dets):
            if j not in matched:
                tr = Tracklet(len(tracklets), [d])
                tracklets.append(tr)
                active.append(tr)
    return tracklets


@dataclass
class StaticCluster:
    """One rest: an unbroken stay of candidates at one spot."""

    x: float
    y: float
    frames: List[int]
    members: set = field(default_factory=set)  # id() of the member detections
    width: float = 0.0  # median width of the resting object's sightings
    launched: bool = False
    arrived: bool = False
    nudged: bool = False  # rolled a short way from a rest of the match ball (see mark_launches)
    group: int = -1  # the spot: rests of one group are at the same place

    @property
    def match_ball(self) -> bool:
        return self.launched or self.arrived or self.nudged

    @property
    def first(self) -> int:
        return self.frames[0]

    @property
    def last(self) -> int:
        return self.frames[-1]


def static_clusters(per_frame: List[List[Detection]], fps: float, s: SolverSettings) -> List[StaticCluster]:
    """Rests: unbroken stays at one spot of at least static_min_s at static_min_duty; members are marked
    static."""
    groups: List[Dict[str, Any]] = []
    for dets in per_frame:
        for d in dets:
            best, best_dist = None, s.static_radius_px
            for g in groups:
                dist = float(np.hypot(d.x - g["x"], d.y - g["y"]))
                if dist <= best_dist:
                    best, best_dist = g, dist
            if best is None:
                groups.append({"x": d.x, "y": d.y, "n": 1, "members": [d]})
            else:
                best["n"] += 1
                best["x"] += (d.x - best["x"]) / best["n"]
                best["y"] += (d.y - best["y"]) / best["n"]
                best["members"].append(d)
    clusters = []
    split = max(1, int(round(s.static_split_s * fps)))
    for group, g in enumerate(groups):
        members = sorted(g["members"], key=lambda m: m.frame)
        runs, run = [], [members[0]]
        for m in members[1:]:
            if m.frame - run[-1].frame > split:
                runs.append(run)
                run = []
            run.append(m)
        runs.append(run)
        for run in runs:
            frames = sorted({m.frame for m in run})
            span = frames[-1] - frames[0] + 1
            if span / fps >= s.static_min_s and len(frames) / span >= s.static_min_duty:
                width = float(np.median([max(m.w, m.h) for m in run]))
                clusters.append(StaticCluster(g["x"], g["y"], frames, {id(m) for m in run}, width, group=group))
                for m in run:
                    m.static = True
    return clusters


def _moved(c: StaticCluster, tr: Tracklet, s: SolverSettings, leaving: bool) -> bool:
    """Tracklet tr carried the object resting in c away as the rest ended (leaving) or brought it there,
    moving, as the rest began (not leaving). Either tr holds the rest's sightings and, at the rest's end
    (start), goes on (came from) at least launch_min_disp_bw ball widths away, or a kick or the arrival
    broke the tracklet and tr starts (ends) within launch_window_frames of the rest's end (start), at the
    spot or heading away from it (towards it). A ball passing a spare ball mid-rest does neither: the spare
    ball's rest goes on."""
    w = max(s.min_width_px, tr.width(at_end=not leaving))
    reach = max(s.static_radius_px, s.launch_min_disp_bw * w)

    def far(dets: Sequence[Detection]) -> bool:
        return any(np.hypot(d.x - c.x, d.y - c.y) >= reach for d in dets)

    rested = [k for k, d in enumerate(tr.dets) if id(d) in c.members]
    if len(rested) >= 3:
        if leaving:
            k = rested[-1]
            return tr.dets[k].frame >= c.last - s.launch_window_frames and far(tr.dets[k + 1 :])
        k = rested[0]
        return tr.dets[k].frame <= c.first + s.launch_window_frames and far(tr.dets[:k])
    edge, rest_edge = (tr.dets[0], c.last) if leaving else (tr.dets[-1], c.first)
    if abs(edge.frame - rest_edge) > s.launch_window_frames:
        return False
    # A tracklet that does not hold the rest's sightings must look like a ball to carry it away or bring
    # it: at least 3 sightings that score like a ball on average.
    if len(tr.dets) < 3 or float(np.mean([d.score for d in tr.dets])) < s.score_threshold:
        return False
    edge_dist = float(np.hypot(edge.x - c.x, edge.y - c.y))
    if edge_dist <= s.static_radius_px + 1.5 * w:
        return far(tr.dets)
    # A kick blurs the ball for a few frames, and an arrival can go unseen: tr's first (last) sighting is
    # then away from the spot. It still counts if tr is a moving ball the size of the resting one (it
    # moves at least the launch distance and is within 2x the rest's width), the ball could have covered
    # the distance in the gap, and tr heads away from the spot (towards it, for an arrival).
    gap = edge.frame - rest_edge if leaving else rest_edge - edge.frame
    if gap < 1 or tr.displacement() < reach:
        return False
    rest_w = max(s.min_width_px, c.width)
    if not 0.5 <= w / rest_w <= 2.0:
        return False
    if edge_dist / w > s.max_speed_bw_per_frame * gap + s.jump_slack_bw:
        return False
    run = tr.dets[:5] if leaving else tr.dets[-5:][::-1]  # from the edge outwards
    out_x, out_y = run[-1].x - run[0].x, run[-1].y - run[0].y
    from_x, from_y = run[0].x - c.x, run[0].y - c.y
    if np.hypot(run[-1].x - c.x, run[-1].y - c.y) <= edge_dist:
        return False
    cos = (out_x * from_x + out_y * from_y) / (np.hypot(out_x, out_y) * np.hypot(from_x, from_y) + 1e-9)
    return bool(cos >= 0.5)


def stays(clusters: List[StaticCluster], fps: float, s: SolverSettings) -> List[List[StaticCluster]]:
    """Rests at one spot, in time order, no more than static_resume_s apart: one object's stay there."""
    resume = int(round(s.static_resume_s * fps))
    by_spot: Dict[int, List[StaticCluster]] = {}
    for c in clusters:
        by_spot.setdefault(c.group, []).append(c)
    out: List[List[StaticCluster]] = []
    for spot in by_spot.values():
        spot.sort(key=lambda c: c.first)
        stay = [spot[0]]
        for c in spot[1:]:
            if c.first - stay[-1].last <= resume:
                stay.append(c)
            else:
                out.append(stay)
                stay = [c]
        out.append(stay)
    return out


def mark_launches(clusters: List[StaticCluster], tracklets: List[Tracklet], s: SolverSettings, fps: float) -> None:
    """A stay the object left (at its end) or arrived at (at its start), moving, was the match ball: the
    sightings of all its rests are no longer static."""
    window = s.launch_window_frames

    def near(c: StaticCluster) -> List[Tracklet]:
        return [tr for tr in tracklets if tr.end >= c.first - window and tr.start <= c.last + window]

    freed: set = set()
    all_stays = sorted(stays(clusters, fps, s), key=lambda stay: stay[0].first)
    for stay in all_stays:
        first, last = stay[0], stay[-1]
        launched = any(_moved(last, tr, s, leaving=True) for tr in near(last))
        arrived = any(_moved(first, tr, s, leaving=False) for tr in near(first))
        for c in stay:
            c.launched, c.arrived = launched, arrived
            if launched or arrived:
                freed |= c.members
    # A nudge: the match ball at rest, never seen leaving, is rolled less than the launch distance and rests
    # again. A stay that begins after such a stay ended (no overlap, so never a ball resting beside it), within
    # static_resume_s, within the launch distance of it and the same size, is the same ball. It only adds the
    # match ball, in time order, so a chain of nudges carries it on.
    resume = int(round(s.static_resume_s * fps))
    for k, stay in enumerate(all_stays):
        first = stay[0]
        if first.match_ball:
            continue
        for prev in all_stays[:k]:
            end = prev[-1]
            if not end.match_ball or end.launched or not 0 < first.first - end.last <= resume:
                continue
            w = max(s.min_width_px, end.width)
            if not 0.5 <= max(s.min_width_px, first.width) / w <= 2.0:
                continue
            if np.hypot(first.x - end.x, first.y - end.y) <= max(s.static_radius_px, s.launch_min_disp_bw * w):
                for c in stay:
                    c.nudged = True
                    freed |= c.members
                break
    if freed:
        for tr in tracklets:
            for d in tr.dets:
                if id(d) in freed:
                    d.static = False


def _det_reward(d: Detection, s: SolverSettings) -> float:
    return s.score_weight * (d.score - s.score_threshold) - (s.static_penalty if d.static else 0.0)


def tracklet_reward(tr: Tracklet, s: SolverSettings) -> float:
    reward = 0.0
    for d in tr.dets:
        reward += _det_reward(d, s)
    w = max(s.min_width_px, tr.width(at_end=False))
    reward += s.move_bonus_per_bw * min(tr.displacement() / w, s.move_bonus_cap_bw)
    return reward


def _handover(a: Tracklet, b: Tracklet, s: SolverSettings) -> Optional[Detection]:
    """a's last sighting before b starts, if b may follow a (b starts after a, and overlaps a's end by at
    most link_overlap_max frames)."""
    if b.start <= a.start or a.end - b.start + 1 > s.link_overlap_max:
        return None
    if a.end < b.start:
        return a.dets[-1]
    return [d for d in a.dets if d.frame < b.start][-1]


def transition_cost(a: Tracklet, b: Tracklet, fps: float, s: SolverSettings) -> Optional[float]:
    p = _handover(a, b, s)
    if p is None:
        return None
    gap = b.start - p.frame
    if gap < 1 or gap > s.max_link_gap_s * fps:
        return None
    q = b.dets[0]
    w = max(s.min_width_px, (a.width(at_end=True) + b.width(at_end=False)) / 2.0)
    dist = float(np.hypot(q.x - p.x, q.y - p.y)) / w
    if dist > s.max_speed_bw_per_frame * gap + s.jump_slack_bw:
        return None
    return s.gap_cost_per_frame * gap + s.jump_cost * dist / np.sqrt(gap)


class _MaxTree:
    """Prefix maximum over frame indices (a Fenwick tree): the best path ending at or before a frame."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.value = [-np.inf] * (size + 1)
        self.arg: List[Optional[int]] = [None] * (size + 1)

    def update(self, position: int, value: float, arg: int) -> None:
        i = position + 1
        while i <= self.size:
            if value > self.value[i]:
                self.value[i], self.arg[i] = value, arg
            i += i & -i

    def query(self, position: int) -> Tuple[float, Optional[int]]:
        best, arg, i = -np.inf, None, min(position + 1, self.size)
        while i > 0:
            if self.value[i] > best:
                best, arg = self.value[i], self.arg[i]
            i -= i & -i
        return best, arg


def best_path(tracklets: List[Tracklet], fps: float, s: SolverSettings) -> Tuple[List[int], List[bool]]:
    """Exact DP over tracklets in time order. Returns the chosen tracklets and, for each, whether it
    continues the one before it (False = a restart, after no ball or after an unrelated object)."""
    if not tracklets:
        return [], []
    order = sorted(range(len(tracklets)), key=lambda i: (tracklets[i].start, tracklets[i].end))
    first = min(tr.start for tr in tracklets)
    span = max(tr.end for tr in tracklets) - first + 1
    tree = _MaxTree(span)
    by_end: Dict[int, List[int]] = {}
    best: Dict[int, float] = {}
    back: Dict[int, Tuple[Optional[int], bool]] = {}
    max_gap = int(s.max_link_gap_s * fps)
    for i in order:
        tr = tracklets[i]
        reward = tracklet_reward(tr, s)
        # restart: after the best path that ended before this one starts, or after nothing
        before, arg = tree.query(tr.start - first - 1) if tr.start > first else (-np.inf, None)
        chosen, chosen_back = reward - s.restart_cost, (None, False)
        if before > 0:
            chosen, chosen_back = before + reward - s.restart_cost, (arg, False)
        # continue: from a tracklet that ended within max_gap frames before this one starts, or that
        # this one takes over from (its tail, from this one's start on, is dropped with its reward)
        for end in range(max(first, tr.start - max_gap), tr.start + s.link_overlap_max):
            for j in by_end.get(end, ()):
                cost = transition_cost(tracklets[j], tr, fps, s)
                if cost is None:
                    continue
                tail = sum(_det_reward(d, s) for d in tracklets[j].dets if d.frame >= tr.start)
                total = best[j] - tail + reward - cost
                if total > chosen:
                    chosen, chosen_back = total, (j, True)
        best[i], back[i] = chosen, chosen_back
        by_end.setdefault(tr.end, []).append(i)
        tree.update(tr.end - first, chosen, i)
    k = max(best, key=lambda i: best[i])
    if best[k] <= 0:
        return [], []
    path, links = [], []
    node: Optional[int] = k
    while node is not None:
        prev, linked = back[node]
        path.append(node)
        links.append(linked)
        node = prev
    return path[::-1], links[::-1]


def solve(record: Dict[str, Any], settings: SolverSettings = SolverSettings()) -> Dict[str, Any]:
    """One camera's slice of candidates -> one ball per frame (or none)."""
    fps = float(record.get("fps") or 30.0)
    per_frame = _detections(record["frames"])
    clusters = static_clusters(per_frame, fps, settings)
    tracklets = build_tracklets(per_frame, settings)
    mark_launches(clusters, tracklets, settings, fps)
    path, links = best_path(tracklets, fps, settings)
    first = int(record["frames"][0]["f"]) if record["frames"] else 0
    out: Dict[int, Dict[str, Any]] = {}
    chain = 0
    prev_last: Optional[Detection] = None
    for n, (idx, linked) in enumerate(zip(path, links)):
        tr = tracklets[idx]
        upto = tracklets[path[n + 1]].start if n + 1 < len(path) else tr.end + 1  # a successor takes over
        dets = [d for d in tr.dets if d.frame < upto]
        if not linked:
            chain += 1
        elif prev_last is not None:
            _fill(out, prev_last, dets[0], chain, settings)
        for a, b in zip(dets, dets[1:]):
            _fill(out, a, b, chain, settings)
        for d in dets:
            out[d.frame] = {
                "x": d.x,
                "y": d.y,
                "w": d.w,
                "h": d.h,
                "score": d.score,
                "source": "detection",
                "chain": chain,
                "static": d.static,
            }
        prev_last = dets[-1]
    frames = []
    for fr in record["frames"]:
        f = int(fr["f"])
        frames.append({"frame_index": f, **out[f]} if f in out else {"frame_index": f})
    return {
        "version": SOLVER_VERSION,
        "settings": asdict(settings),
        "first_frame": first,
        "tracklets": len(tracklets),
        "static_clusters": [
            {
                "x": round(c.x, 1),
                "y": round(c.y, 1),
                "first": c.first,
                "last": c.last,
                "n": len(c.frames),
                "launched": c.launched,
                "arrived": c.arrived,
                "nudged": c.nudged,
                "match_ball": c.match_ball,
            }
            for c in clusters
        ],
        "chains": chain,
        "frames": frames,
    }


def _fill(out: Dict[int, Dict[str, Any]], a: Detection, b: Detection, chain: int, s: SolverSettings) -> None:
    gap = b.frame - a.frame
    if gap <= 1 or gap - 1 > s.fill_max_gap:
        return
    for k in range(1, gap):
        t = k / gap
        out[a.frame + k] = {
            "x": a.x + (b.x - a.x) * t,
            "y": a.y + (b.y - a.y) * t,
            "w": a.w + (b.w - a.w) * t,
            "h": a.h + (b.h - a.h) * t,
            "score": min(a.score, b.score),
            "source": "prediction",
            "chain": chain,
            "static": False,
        }
