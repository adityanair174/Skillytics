"""Score a run's touches, passes and possession against a person's touch labels (see ``serve_touch_labeler``).

The labels hold, for a few windows of the match, every moment a player starts a spell on the ball (frame and team
A/B; for touches the person also clicked, the camera and the point on that player) and every stoppage. From them:

- **touches**: each labelled touch is paired with the run's touch (the start of a possession segment) nearest in
  time, one to one, within a tolerance;
- **right player**: a clicked point is resolved to the person box the run had at that frame (``pick_frame`` when the
  click was on another frame) on that camera; a touch answered "same as the previous touch" takes that touch's
  player. The run's touch must name the same global id;
- **passes**: consecutive labelled touches with no stoppage between them are a pass if both teams are the same
  and a turnover if not, compared with the run's pass events by both ends' times;
- **passes and tackles**: as football stats count them (``game_analytics.classify_ball_moves``), for the labels and
  the run alike. To a teammate is a completed pass; to the other team after the ball moved a few metres, a pass
  intercepted; to the other team where it barely moved, a tackle (not a pass); a pass followed by the other team's
  restart went out of play (unsuccessful). A player's own next touch is not a pass. The labels' ball positions are
  the clicked players'. Needs the "who touched it" answers;
- **player touches**: labelled touches per player against the run's, for players with ``MIN_PLAYER_TOUCHES``;
- **possession**: each labelled touch holds the ball for its team until the next touch or stoppage, at most
  ``MAX_HOLD_S``.

The labels are tied to frames of the videos, not to a run, so any later run over the same videos can be scored.
Team A/B is paired with the run's team_a/team_b in the way that agrees with more touches.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..game_analytics import TACKLE_MAX_DISTANCE_M, classify_ball_moves, possession_call
from .build_player_identity_label_pack import person_boxes_at
from .build_touch_label_pack import run_alignment

SCORE_SCHEMA = "touch_label_score/1"
MAX_HOLD_S = 10.0
DETECTIONS_FILES = {"left": "detections_left_tracks.json", "right": "detections_right_tracks.json"}
MIN_PLAYER_TOUCHES = 5
# One check per stat a player sees, proposed 2026-11-01 for track E of docs/product/PRO_KICK_PILOT_PLAN_2026_11.md;
# Aditya decides. The first bar (touches found, right player, every touch pair found as a pass) counted a player's
# own next touch as a pass, which the run never does; those numbers stay in the report as diagnostics.
PROPOSED_BAR = {
    "possession_share_points_max": 10.0,
    "touch_count_error_max": 0.20,
    "pass_count_error_max": 0.20,
    "completion_points_max": 10.0,
    "player_touches_error_max": 0.25,
    "player_touches_share_min": 0.80,
}
# Pass and player checks are measured only when this share of the answers is known (not tapped-only or "cannot tell").
MIN_KNOWN_SHARE = 0.90


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return round(numerator / denominator, 4) if denominator else None


def match_in_time(a: Sequence[int], b: Sequence[int], tolerance: int) -> List[Tuple[int, int]]:
    """One-to-one pairs (index in a, index in b) within ``tolerance`` frames, closest pairs first."""
    candidates = sorted(
        (abs(fa - fb), i, j) for i, fa in enumerate(a) for j, fb in enumerate(b) if abs(fa - fb) <= tolerance
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs: List[Tuple[int, int]] = []
    for _, i, j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def labelled_passes(events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Consecutive touches of one window with no stoppage between them: same team = pass, else turnover."""
    passes: List[Dict[str, Any]] = []
    previous: Optional[Dict[str, Any]] = None
    for event in sorted(events, key=lambda e: e["aligned_frame"]):
        if event["kind"] == "stoppage":
            previous = None
            continue
        if previous is not None:
            passes.append(
                {
                    "from_frame": previous["aligned_frame"],
                    "to_frame": event["aligned_frame"],
                    "from_team": previous["team"],
                    "to_team": event["team"],
                    "completed": previous["team"] == event["team"],
                }
            )
        previous = event
    return passes


def labelled_players(
    events: Sequence[Dict[str, Any]], resolve: Callable[[Dict[str, Any]], Optional[int]]
) -> Dict[str, Optional[int]]:
    """Event id -> the run's id of the player who made each labelled touch: a click resolved by ``resolve``, the
    previous touch's player for ``same_as_previous``, else None (tapped only, cannot tell, or no previous touch)."""
    players: Dict[str, Optional[int]] = {}
    previous: Optional[Dict[str, Any]] = None
    for event in sorted(events, key=lambda e: e["aligned_frame"]):
        if event["kind"] == "stoppage":
            previous = None
            continue
        if event.get("camera") is not None:
            players[event["id"]] = resolve(event)
        elif event.get("same_as_previous") and previous is not None:
            players[event["id"]] = players[previous["id"]]
        else:
            players[event["id"]] = None
        previous = event
    return players


def labelled_sequence(
    events: Sequence[Dict[str, Any]], players: Dict[str, Optional[int]], positions: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Labelled touches in order, as ``classify_ball_moves`` takes them: a stoppage makes the next touch a restart."""
    sequence: List[Dict[str, Any]] = []
    restart = False
    for event in sorted(events, key=lambda e: e["aligned_frame"]):
        if event["kind"] == "stoppage":
            restart = True
            continue
        sequence.append(
            {
                "frame": event["aligned_frame"],
                "player": players.get(event["id"]),
                "team": event["team"],
                "xy": positions.get(event["id"]),
                "restart": restart,
            }
        )
        restart = False
    return sequence


def run_sequence(run_touches: Sequence[Dict[str, Any]], team_of: Dict[int, Optional[str]]) -> List[Dict[str, Any]]:
    """The run's touches in order, as ``classify_ball_moves`` takes them (the run does not mark stoppages)."""
    sequence = []
    for touch in run_touches:
        team = _run_team(touch, team_of)
        sequence.append(
            {
                "frame": int(touch["aligned_frame_index"]),
                "player": int(touch["player_id"]),
                "team": team if team in ("team_a", "team_b") else None,
                "xy": touch.get("ball_xy_m"),
                "restart": bool(touch.get("restart")),
            }
        )
    return sequence


def _outcomes(moves: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"completed": 0, "intercepted": 0, "out_of_play": 0, "tackles": 0}
    for move in moves:
        counts["tackles" if move["kind"] == "tackle" else move["outcome"]] += 1
    return counts


def labelled_possession(
    events: Sequence[Dict[str, Any]], window_end: int, max_hold_frames: Optional[int] = None
) -> Dict[str, int]:
    """Frames each team holds the ball: from each touch to the next touch or stoppage (or the window's end),
    at most ``max_hold_frames`` per touch so one forgotten stoppage cannot hand a team the rest of the window."""
    held = {"A": 0, "B": 0}
    ordered = sorted(events, key=lambda e: e["aligned_frame"])
    for i, event in enumerate(ordered):
        if event["kind"] != "touch":
            continue
        end = ordered[i + 1]["aligned_frame"] if i + 1 < len(ordered) else window_end
        hold = max(0, end - event["aligned_frame"])
        held[event["team"]] += hold if max_hold_frames is None else min(hold, max_hold_frames)
    return held


def _run_team(touch: Dict[str, Any], team_of: Dict[int, Optional[str]]) -> Optional[str]:
    """The touch classifier's touches carry their team at that moment (a keeper's resolved from their touches);
    proximity touches take the player's match team."""
    return touch["team_id"] if "team_id" in touch else team_of.get(int(touch["player_id"]))


def run_possession(
    touch_events: Iterable[Dict[str, Any]], team_of: Dict[int, Optional[str]], start: int, end: int
) -> Dict[str, int]:
    """Frames of [start, end) inside the run's possession segments, per run team (None = no team)."""
    held: Dict[str, int] = {}
    for touch in touch_events:
        seg_start = int(touch["aligned_frame_index"])
        seg_end = int(touch.get("segment_end_frame", seg_start)) + 1
        overlap = min(seg_end, end) - max(seg_start, start)
        if overlap > 0:
            key = _run_team(touch, team_of) or "none"
            held[key] = held.get(key, 0) + overlap
    return held


def resolve_click(boxes: Sequence[Dict[str, Any]], x: float, y: float) -> Optional[int]:
    """The global id of the clicked person box (``clicked_box``); None if no box is near or it has no global id."""
    box = clicked_box(boxes, x, y)
    return None if box is None else box.get("global_player_id")


def clicked_box(boxes: Sequence[Dict[str, Any]], x: float, y: float) -> Optional[Dict[str, Any]]:
    """The smallest person box holding the point, else the box whose centre is nearest (within 0.75 of its
    height); None if no box is near."""
    inside = [
        b for b in boxes if b["bbox_xyxy"][0] <= x <= b["bbox_xyxy"][2] and b["bbox_xyxy"][1] <= y <= b["bbox_xyxy"][3]
    ]
    if inside:
        return min(
            inside, key=lambda b: (b["bbox_xyxy"][2] - b["bbox_xyxy"][0]) * (b["bbox_xyxy"][3] - b["bbox_xyxy"][1])
        )
    best, best_d = None, None
    for box in boxes:
        x1, y1, x2, y2 = box["bbox_xyxy"]
        d = ((x - (x1 + x2) / 2) ** 2 + (y - (y1 + y2) / 2) ** 2) ** 0.5
        if d <= 0.75 * (y2 - y1) and (best_d is None or d < best_d):
            best, best_d = box, d
    return best


def team_mapping(pairs: Iterable[Tuple[str, Optional[str]]]) -> Dict[str, str]:
    """Labelled team A/B -> run team_a/team_b, whichever pairing more touches agree with."""
    pairs = list(pairs)
    straight = sum(1 for gt, run in pairs if run == {"A": "team_a", "B": "team_b"}[gt])
    swapped = sum(1 for gt, run in pairs if run == {"A": "team_b", "B": "team_a"}[gt])
    return {"A": "team_b", "B": "team_a"} if swapped > straight else {"A": "team_a", "B": "team_b"}


def score_touch_labels(
    pack: Dict[str, Any],
    labels: Dict[str, Any],
    run_dir: Path,
    tolerance_frames: int = 15,
    windows: Optional[Sequence[str]] = None,
    boxes_by_camera: Optional[Dict[str, Dict[int, List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    manifest = _load_json(run_dir / "run_manifest.json")
    run_align = run_alignment(manifest)
    shift = int(pack["alignment"]["left_start_frame"]) - run_align["left_start_frame"]
    starts = {"left": run_align["left_start_frame"], "right": run_align["right_start_frame"]}
    analytics = _load_json(run_dir / "game_analytics.json")
    with (run_dir / "player_metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    team_of = {int(row["global_player_id"]): row.get("team_id") for row in metrics}
    wanted = set(windows or labels.get("done_windows") or [w["id"] for w in pack["windows"]])
    chosen = [w for w in pack["windows"] if w["id"] in wanted]
    if not chosen:
        raise ValueError("No windows to score: mark windows done in the labeller or name them")

    def to_run(frame: int) -> int:
        return int(frame) + shift

    def shifted(event: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(event, aligned_frame=to_run(event["aligned_frame"]))
        if "pick_frame" in event:
            out["pick_frame"] = to_run(event["pick_frame"])
        return out

    events = [shifted(e) for e in labels["events"] if e["window"] in wanted]
    touches = [e for e in events if e["kind"] == "touch"]
    if boxes_by_camera is None:
        boxes_by_camera = {}
        for camera, name in DETECTIONS_FILES.items():
            frames = [
                t.get("pick_frame", t["aligned_frame"]) + starts[camera] for t in touches if t.get("camera") == camera
            ]
            boxes_by_camera[camera] = person_boxes_at(_load_json(run_dir / name), frames) if frames else {}

    def box_of(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        frame = event.get("pick_frame", event["aligned_frame"]) + starts[event["camera"]]
        return clicked_box(boxes_by_camera[event["camera"]].get(frame, []), event["x"], event["y"])

    def resolve(event: Dict[str, Any]) -> Optional[int]:
        box = box_of(event)
        return None if box is None else box.get("global_player_id")

    def locate(event: Dict[str, Any]) -> Optional[List[float]]:
        # Where the clicked player stood: the ball is at their feet when they touch it.
        box = box_of(event)
        return None if box is None or box.get("field_xy_m") is None else list(box["field_xy_m"])

    run_touches_all = analytics.get("touch_events", [])
    run_passes_all = analytics.get("pass_events", [])
    rows = {"possession_gt": {"A": 0, "B": 0}, "possession_run": {}, "window_frames": 0}
    team_pairs: List[Tuple[str, Optional[str]]] = []
    offsets: List[int] = []
    counts = {"labelled": 0, "run": 0, "matched": 0, "clicked": 0, "same_as_previous": 0, "cannot_tell": 0}
    counts |= {"resolved": 0, "right_player": 0}
    pass_counts = {"labelled": 0, "labelled_completed": 0, "run": 0, "run_completed": 0, "run_unknown_team": 0}
    pass_counts |= {"matched": 0, "outcome_agrees": 0}
    move_counts = {"pairs": 0, "same_player": 0, "unknown": 0, "matched_passes": 0}
    labelled_moves: List[Dict[str, Any]] = []
    run_moves: List[Dict[str, Any]] = []
    # The run's moves away from labelled touches with no player: a labelled pair with an unknown player never counts
    # as a pass or tackle, so comparing all of the run's moves with the labels' known ones over-states the run's count
    # by the labels' gaps (6-7% of tapped touches have no player box: about 10% of labelled passes, 28 Nov 2026).
    run_moves_known: List[Dict[str, Any]] = []
    labelled_per_player: Dict[int, int] = {}
    run_per_player: Dict[int, int] = {}
    labelled_team_touches: Dict[str, int] = {}
    run_team_touches: Dict[str, int] = {}
    touches_with_player = 0
    for window in chosen:
        start, end = to_run(window["start_aligned"]), to_run(window["end_aligned"])
        rows["window_frames"] += end - start
        own = [e for e in events if e["window"] == window["id"]]
        gt_touches = sorted((e for e in own if e["kind"] == "touch"), key=lambda e: e["aligned_frame"])
        players = labelled_players(own, resolve)
        # Dead-ball touches (dead_ball_filter) hold the ball for possession (run_possession, below) but do not count.
        run_touches = sorted(
            (t for t in run_touches_all if start <= int(t["aligned_frame_index"]) < end and not t.get("dead_ball")),
            key=lambda t: int(t["aligned_frame_index"]),
        )
        counts["labelled"] += len(gt_touches)
        counts["run"] += len(run_touches)
        for gt in gt_touches:
            labelled_team_touches[gt["team"]] = labelled_team_touches.get(gt["team"], 0) + 1
        for run in run_touches:
            key = _run_team(run, team_of) or "none"
            run_team_touches[key] = run_team_touches.get(key, 0) + 1
        pairs = match_in_time(
            [e["aligned_frame"] for e in gt_touches],
            [int(t["aligned_frame_index"]) for t in run_touches],
            tolerance_frames,
        )
        counts["matched"] += len(pairs)
        for i, j in pairs:
            gt, run = gt_touches[i], run_touches[j]
            offsets.append(int(run["aligned_frame_index"]) - gt["aligned_frame"])
            run_player = int(run["player_id"])
            team_pairs.append((gt["team"], _run_team(run, team_of)))
            if gt.get("camera") is not None:
                counts["clicked"] += 1
            elif gt.get("same_as_previous"):
                counts["same_as_previous"] += 1
            elif gt.get("unseen"):
                counts["cannot_tell"] += 1
            labelled_player = players.get(gt["id"])
            if labelled_player is not None:  # tapped only, cannot tell, or a click on no box: no player to check
                counts["resolved"] += 1
                counts["right_player"] += int(labelled_player == run_player)
        for gt in gt_touches:
            if players.get(gt["id"]) is not None:
                touches_with_player += 1
                labelled_per_player[players[gt["id"]]] = labelled_per_player.get(players[gt["id"]], 0) + 1
        for run in run_touches:
            run_per_player[int(run["player_id"])] = run_per_player.get(int(run["player_id"]), 0) + 1
        gt_passes = labelled_passes(own)
        run_passes = [p for p in run_passes_all if start <= int(p["from_frame"]) < end]
        pass_counts["labelled"] += len(gt_passes)
        pass_counts["labelled_completed"] += sum(p["completed"] for p in gt_passes)
        pass_counts["run"] += len(run_passes)
        pass_counts["run_completed"] += sum(bool(p.get("success")) for p in run_passes)
        pass_counts["run_unknown_team"] += sum(
            p.get("from_team") is None or p.get("to_team") is None for p in run_passes
        )
        pass_pairs = _match_passes(gt_passes, run_passes, tolerance_frames)
        pass_counts["matched"] += len(pass_pairs)
        pass_counts["outcome_agrees"] += sum(
            gt_passes[i]["completed"] == bool(run_passes[j].get("success")) for i, j in pass_pairs
        )
        sequence = labelled_sequence(own, players, labelled_players(own, locate))
        moves, pair_counts = classify_ball_moves(sequence)
        for key, value in pair_counts.items():
            move_counts[key] += value
        run_window_moves, _ = classify_ball_moves(run_sequence(run_touches, team_of))
        move_counts["matched_passes"] += len(
            _match_passes(
                [m for m in moves if m["kind"] == "pass"],
                [m for m in run_window_moves if m["kind"] == "pass"],
                tolerance_frames,
            )
        )
        labelled_moves += moves
        run_moves += run_window_moves
        unknown = [s["frame"] for s in sequence if s.get("player") is None]
        run_moves_known += [m for m in run_window_moves if not _near_any(m, unknown, tolerance_frames)]
        for team, frames in labelled_possession(own, end, int(MAX_HOLD_S * float(pack["fps"]))).items():
            rows["possession_gt"][team] += frames
        for team, frames in run_possession(run_touches_all, team_of, start, end).items():
            rows["possession_run"][team] = rows["possession_run"].get(team, 0) + frames

    mapping = team_mapping(team_pairs)
    team_scored = [(gt, run) for gt, run in team_pairs if run in ("team_a", "team_b")]
    team_right = sum(1 for gt, run in team_scored if mapping[gt] == run)
    gt_held = rows["possession_gt"]["A"] + rows["possession_gt"]["B"]
    run_a = rows["possession_run"].get(mapping["A"], 0)
    run_b = rows["possession_run"].get(mapping["B"], 0)
    gt_completion = _pct(pass_counts["labelled_completed"], pass_counts["labelled"])
    run_completion = _pct(pass_counts["run_completed"], pass_counts["run"])
    labelled_outcomes, run_outcomes = _outcomes(labelled_moves), _outcomes(run_moves)
    labelled_passes_n = sum(labelled_outcomes[k] for k in ("completed", "intercepted", "out_of_play"))
    run_passes_n = sum(run_outcomes[k] for k in ("completed", "intercepted", "out_of_play"))
    run_known_outcomes = _outcomes(run_moves_known)
    run_known_passes_n = sum(run_known_outcomes[k] for k in ("completed", "intercepted", "out_of_play"))
    player_rows = [
        {
            "player_id": pid,
            "labelled": n,
            "run": run_per_player.get(pid, 0),
            "error": round((run_per_player.get(pid, 0) - n) / n, 3),
        }
        for pid, n in sorted(labelled_per_player.items())
        if n >= MIN_PLAYER_TOUCHES
    ]
    within = [r for r in player_rows if abs(r["error"]) <= PROPOSED_BAR["player_touches_error_max"]]
    report = {
        "schema": SCORE_SCHEMA,
        "run_dir": str(run_dir),
        "windows": [w["id"] for w in chosen],
        "window_seconds": round(rows["window_frames"] / float(pack["fps"]), 1),
        "tolerance_frames": int(tolerance_frames),
        "touches": {
            "labelled": counts["labelled"],
            "run": counts["run"],
            "matched": counts["matched"],
            "recall": _rate(counts["matched"], counts["labelled"]),
            "precision": _rate(counts["matched"], counts["run"]),
            "median_run_minus_labelled_frames": statistics.median(offsets) if offsets else None,
        },
        "player": {
            "matched_touches": counts["matched"],
            "clicked": counts["clicked"],
            "with_known_player": counts["resolved"],
            "same_as_previous": counts["same_as_previous"],
            "cannot_tell": counts["cannot_tell"],
            "unresolved": counts["clicked"] + counts["same_as_previous"] - counts["resolved"],
            "right_player": counts["right_player"],
            "right_player_rate": _rate(counts["right_player"], counts["resolved"]),
        },
        "player_touches": {
            "labelled_touches": counts["labelled"],
            "with_known_player": touches_with_player,
            "known_share": _rate(touches_with_player, counts["labelled"]),
            "min_labelled": MIN_PLAYER_TOUCHES,
            "players": player_rows,
            "within_share": _rate(len(within), len(player_rows)),
            "median_abs_error": round(statistics.median(abs(r["error"]) for r in player_rows), 3)
            if player_rows
            else None,
        },
        "team": {
            "mapping": mapping,
            "scored": len(team_scored),
            "right": team_right,
            "rate": _rate(team_right, len(team_scored)),
        },
        "passes": {
            "labelled": pass_counts["labelled"],
            "labelled_completed": pass_counts["labelled_completed"],
            "labelled_completion_pct": gt_completion,
            "run": pass_counts["run"],
            "run_completed": pass_counts["run_completed"],
            "run_unknown_team": pass_counts["run_unknown_team"],
            "run_completion_pct": run_completion,
            "matched": pass_counts["matched"],
            "recall": _rate(pass_counts["matched"], pass_counts["labelled"]),
            "precision": _rate(pass_counts["matched"], pass_counts["run"]),
            "outcome_agreement": _rate(pass_counts["outcome_agrees"], pass_counts["matched"]),
        },
        "passes_and_tackles": {
            "tackle_max_m": TACKLE_MAX_DISTANCE_M,
            "labelled_pairs": move_counts["pairs"],
            "same_player_pairs": move_counts["same_player"],
            "unknown_pairs": move_counts["unknown"],
            "known_share": _rate(move_counts["pairs"] - move_counts["unknown"], move_counts["pairs"]),
            "labelled": labelled_outcomes,
            "run": run_outcomes,
            "labelled_passes": labelled_passes_n,
            "run_passes": run_passes_n,
            "matched_passes": move_counts["matched_passes"],
            "pass_recall": _rate(move_counts["matched_passes"], labelled_passes_n),
            "pass_count_error": _ratio_error(run_passes_n, labelled_passes_n),
            "tackle_count_error": _ratio_error(run_outcomes["tackles"], labelled_outcomes["tackles"]),
            "labelled_completion_pct": _pct(labelled_outcomes["completed"], labelled_passes_n),
            "run_completion_pct": _pct(run_outcomes["completed"], run_passes_n),
            # Like for like with the labels' known pairs: the run's moves near a labelled touch with no player left out.
            "known_players": {
                "run": run_known_outcomes,
                "run_passes": run_known_passes_n,
                "pass_count_error": _ratio_error(run_known_passes_n, labelled_passes_n),
                "tackle_count_error": _ratio_error(run_known_outcomes["tackles"], labelled_outcomes["tackles"]),
                "run_completion_pct": _pct(run_known_outcomes["completed"], run_known_passes_n),
            },
        },
        "possession": {
            "labelled_held_pct_of_windows": _pct(gt_held, rows["window_frames"]),
            "run_held_pct_of_windows": _pct(sum(rows["possession_run"].values()), rows["window_frames"]),
            "labelled_team_a_share_pct": _pct(rows["possession_gt"]["A"], gt_held),
            "run_team_a_share_pct": _pct(run_a, run_a + run_b),
            # Who had more of the ball, as the report shows it: "even", or the team, in the labels' A/B terms.
            "labelled_call": _call_ab(possession_call(_pct(rows["possession_gt"]["A"], gt_held))),
            "run_call": _call_ab(possession_call(_pct(run_a, run_a + run_b))),
        },
    }
    report["team_totals"] = team_totals(
        mapping, labelled_team_touches, run_team_touches, labelled_moves, run_moves, move_counts, run_moves_known
    )
    report["proposed_bar"] = proposed_bar(report)
    return report


def team_totals(
    mapping: Dict[str, str],
    labelled_touches: Dict[str, int],
    run_touches: Dict[str, int],
    labelled_moves: Sequence[Dict[str, Any]],
    run_moves: Sequence[Dict[str, Any]],
    move_counts: Dict[str, int],
    run_moves_known: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Each team's totals, labels against the run: what a team-level stat shows. Pooled counts can be right while each
    team's is wrong (one team's extras cancel the other's misses). With ``run_moves_known`` (the run's moves away from
    labelled touches with no player), each team also gets its passes and completion like for like with the labels'
    known pairs."""

    def moves_of(moves: Sequence[Dict[str, Any]], team: str) -> Dict[str, Any]:
        own = [m for m in moves if m["kind"] == "pass" and m["from_team"] == team]
        completed = sum(1 for m in own if m["outcome"] == "completed")
        tackles = sum(1 for m in moves if m["kind"] == "tackle" and m["to_team"] == team)
        return {
            "passes": len(own),
            "completed": completed,
            "completion_pct": _pct(completed, len(own)),
            "tackles_won": tackles,
        }

    out: Dict[str, Any] = {}
    for letter in ("A", "B"):
        run_team = mapping[letter]
        labelled = {"touches": labelled_touches.get(letter, 0), **moves_of(labelled_moves, letter)}
        run = {"touches": run_touches.get(run_team, 0), **moves_of(run_moves, run_team)}
        out[letter] = {
            "run_team": run_team,
            "labelled": labelled,
            "run": run,
            "touch_count_error": _ratio_error(run["touches"], labelled["touches"]),
            "pass_count_error": _ratio_error(run["passes"], labelled["passes"]),
            "completion_gap_points": None
            if labelled["completion_pct"] is None or run["completion_pct"] is None
            else round(abs(labelled["completion_pct"] - run["completion_pct"]), 1),
        }
        if run_moves_known is not None:
            known = moves_of(run_moves_known, run_team)
            out[letter]["run_known_players"] = known
            out[letter]["pass_count_error_known_players"] = _ratio_error(known["passes"], labelled["passes"])
            out[letter]["completion_gap_points_known_players"] = (
                None
                if labelled["completion_pct"] is None or known["completion_pct"] is None
                else round(abs(labelled["completion_pct"] - known["completion_pct"]), 1)
            )
    out["passes_known_share"] = _rate(move_counts["pairs"] - move_counts["unknown"], move_counts["pairs"])
    return out


def _near_any(move: Dict[str, Any], frames: Sequence[int], tolerance: int) -> bool:
    """The move starts or ends within ``tolerance`` frames of one of ``frames``."""
    ends = (int(move["from_frame"]), int(move["to_frame"]))
    return any(abs(end - f) <= tolerance for f in frames for end in ends)


def _call_ab(call: Optional[str]) -> Optional[str]:
    """``possession_call`` in the labels' terms: the share passed in is team A's, so "team_a" means A."""
    return {"team_a": "A", "team_b": "B"}.get(call, call) if call else None


def _ratio_error(run: int, labelled: int) -> Optional[float]:
    return round((run - labelled) / labelled, 3) if labelled else None


def _pct(numerator: float, denominator: float) -> Optional[float]:
    return round(100.0 * numerator / denominator, 1) if denominator else None


def _match_passes(gt: Sequence[Dict[str, Any]], run: Sequence[Dict[str, Any]], tolerance: int) -> List[Tuple[int, int]]:
    candidates = []
    for i, g in enumerate(gt):
        for j, r in enumerate(run):
            d_from = abs(int(r["from_frame"]) - g["from_frame"])
            d_to = abs(int(r["to_frame"]) - g["to_frame"])
            if d_from <= tolerance and d_to <= tolerance:
                candidates.append((d_from + d_to, i, j))
    used_g: set[int] = set()
    used_r: set[int] = set()
    pairs = []
    for _, i, j in sorted(candidates):
        if i not in used_g and j not in used_r:
            used_g.add(i)
            used_r.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def proposed_bar(report: Dict[str, Any]) -> Dict[str, Any]:
    bar = PROPOSED_BAR
    possession = report["possession"]
    share_gap = (
        None
        if possession["labelled_team_a_share_pct"] is None or possession["run_team_a_share_pct"] is None
        else round(abs(possession["labelled_team_a_share_pct"] - possession["run_team_a_share_pct"]), 1)
    )
    touches = report["touches"]
    touch_error = (
        round((touches["run"] - touches["labelled"]) / touches["labelled"], 3) if touches["labelled"] else None
    )
    moves = report["passes_and_tackles"]
    passes_known = moves["known_share"] is not None and moves["known_share"] >= MIN_KNOWN_SHARE
    completion_gap = (
        None
        if not passes_known or moves["labelled_completion_pct"] is None or moves["run_completion_pct"] is None
        else round(abs(moves["labelled_completion_pct"] - moves["run_completion_pct"]), 1)
    )
    player = report["player_touches"]
    players_known = player["known_share"] is not None and player["known_share"] >= MIN_KNOWN_SHARE
    teams = report.get("team_totals") or {}

    def each_team(key: str, limit: float, needs_known_passes: bool) -> Optional[bool]:
        values = [(teams.get(letter) or {}).get(key) for letter in ("A", "B")]
        if not teams or any(v is None for v in values) or (needs_known_passes and not passes_known):
            return None
        return all(abs(v) <= limit for v in values)

    checks = {
        "possession_share": None if share_gap is None else share_gap <= bar["possession_share_points_max"],
        "possession_edge": (
            None
            if possession["labelled_call"] is None or possession["run_call"] is None
            else possession["labelled_call"] == possession["run_call"]
        ),
        "touch_count": None if touch_error is None else abs(touch_error) <= bar["touch_count_error_max"],
        "pass_count": (
            None
            if not passes_known or moves["pass_count_error"] is None
            else abs(moves["pass_count_error"]) <= bar["pass_count_error_max"]
        ),
        "completion": None if completion_gap is None else completion_gap <= bar["completion_points_max"],
        # What a team-level stat shows: each team's own total.
        "team_touch_counts": each_team("touch_count_error", bar["touch_count_error_max"], False),
        "team_pass_counts": each_team("pass_count_error", bar["pass_count_error_max"], True),
        "team_completion": each_team("completion_gap_points", bar["completion_points_max"], True),
        "player_touches": (
            None
            if not players_known or player["within_share"] is None
            else player["within_share"] >= bar["player_touches_share_min"]
        ),
    }
    # A check with nothing to measure (no "who touched it" answers yet, or too many unknown) is reported, not failed;
    # each stat is shown or withheld on its own check.
    measured = [v for v in checks.values() if v is not None]
    return {
        "thresholds": bar | {"min_known_share": MIN_KNOWN_SHARE},
        "possession_share_gap_points": share_gap,
        "touch_count_error": touch_error,
        "completion_gap_points": completion_gap,
        "checks": checks,
        "not_measured": sorted(k for k, v in checks.items() if v is None),
        "all_pass": bool(measured) and all(measured),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score a run's touches, passes and possession against touch labels.")
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--labels-json", type=Path, default=None, help="Defaults to <pack-dir>/labels.json.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Defaults to the pack's run.")
    parser.add_argument("--tolerance-frames", type=int, default=15)
    parser.add_argument("--window", action="append", default=None, help="Window id; defaults to windows marked done.")
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    pack = _load_json(args.pack_dir / "pack.json")
    labels = _load_json(args.labels_json or (args.pack_dir / "labels.json"))
    run_dir = (args.run_dir or Path(pack["run_dir"])).resolve()
    report = score_touch_labels(pack, labels, run_dir, args.tolerance_frames, args.window)
    text = json.dumps(report, indent=1)
    if args.out_json:
        args.out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
