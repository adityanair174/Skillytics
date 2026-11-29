"""Why the run's touches differ from a person's touch labels: one cause per missed touch, extra touch and wrong player.

``evaluate_touch_labels`` says how far the run is from the labels. This says why, touch by touch, so a fix can be
aimed at the biggest cause. It redoes the touch stage of a finished run (``touch_detection``) with its internals kept:
the ball track the touch stage sees, the contact peaks, the scored candidates, the stoppage gate and the decisions.
Then, for each labelled window:

- **missed touch** (a labelled touch with no run touch within the tolerance), the first that applies:
  ``ball_lost`` (the touch stage has no ball for most of +-tolerance; split by what the cameras saw: a fusion
  rejection, a camera on a still object such as a spare ball, or nothing), ``no_contact_peak`` (the ball is known
  but its velocity does not change enough), ``no_player_in_reach`` (a peak, but no team player within reach of where
  the run puts the ball), ``stoppage_rule``, ``classifier_rejected``, ``merged`` (a kept touch within the merge time
  took it);
- **extra touch** (a run touch with no labelled touch): ``dead_ball`` (inside a labelled stoppage), ``duplicate``
  (within 1 s of a matched touch; same player, teammate or opponent), ``timing`` (an unmatched labelled touch within
  1.5 s), ``ball_jump`` (the ball track jumps or switches camera next to it), ``other``;
- **wrong player** (a matched touch whose labelled player is known and differs): ``not_tracked``,
  ``identity_split`` (the labelled and the run's player stand within 1 m: one person, two ids), ``ball_far`` (the
  labelled player is 3 m or more from where the run puts the ball; split into ``fusion_other_camera``, ``ball_jump``,
  ``timing`` and ``ball_position``), ``duel`` (an opponent nearer the ball), ``teammate``.

Ball jumps and camera switches are read from the fused ``ball_timeline.json``; still objects from the per-camera
``ball_tracks_<camera>.json`` post-filter. Output: a JSON with counts per window and one row per event.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.diagnose_ball_events \\
      --run-dir output/aws_pilot/qf2_auto_teams --pack-dir data_output/ball_events_gt/qf2_touches_v1 --out-json d.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..dead_ball_filter import counted, mark_dead_balls
from ..touch_detection import (
    DEFAULT_TOUCH_MODEL_PATH,
    KEEPER_FALLBACK_WINDOW_S,
    POSITION_QUALITIES,
    TOUCH_TEAMS,
    TouchModel,
    _frames,
    ball_track,
    candidate_rows,
    contact_frames,
    decide,
    hold_possession,
    in_stoppage,
    load_touch_model,
    players_at,
    resolve_keeper_teams,
    team_speed,
    touch_team_map_of,
    velocity_change,
    with_touch_teams,
)
from .build_player_identity_label_pack import person_boxes_at
from .build_touch_label_pack import run_alignment
from .evaluate_touch_labels import DETECTIONS_FILES, clicked_box, labelled_players, match_in_time

DIAGNOSIS_SCHEMA = "ball_event_diagnosis/1"
JUMP_M_PER_FRAME = 1.0  # 30 m/s at 30 fps: faster than a ball in small-sided football
SWITCH_STEP_M = 0.7  # a change of camera that moves the ball this far in one step
DUPLICATE_S = 1.0
TIMING_S = 1.5
SPLIT_M = 1.0
FAR_M = 3.0


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _camera_of(row: Mapping[str, Any]) -> Optional[str]:
    decision = row.get("fusion_decision")
    if decision == "left_only":
        return "left"
    if decision == "right_only":
        return "right"
    if decision in ("higher_score_disagreement", "higher_score_agreement"):
        return row.get("selected_camera_id")
    if decision == "fused_agree":
        return "both"
    return None


def touch_internals(run_dir: Path, model: TouchModel) -> Dict[str, Any]:
    """The touch stage of ``touch_detection.detect_touches``, with every step kept."""
    manifest = _load(run_dir / "run_manifest.json")
    fps = float(manifest.get("fps") or 30.0)
    field = manifest.get("field") or {}
    field_size = (float(field["length_m"]), float(field["width_m"]))
    n = int(manifest["alignment"]["aligned_frames"])
    timeline = _load(run_dir / "ball_timeline.json")
    positions: Dict[int, Dict[str, Any]] = {}
    teams_path = run_dir / "team_identification.json"
    touch_teams = touch_team_map_of(_load(teams_path) if teams_path.exists() else None)
    for frame in with_touch_teams(_load(run_dir / "field_positions_timeline.json")["frames"], touch_teams):
        index = int(frame.get("aligned_frame_index", -1))
        positions[index] = {
            "players": [
                p for p in frame.get("players", []) if str(p.get("projection_quality") or "exact") in POSITION_QUALITIES
            ]
        }
    xy, seen = ball_track(timeline, n, _frames(model.gap_fill_s, fps), _frames(model.smooth_s, fps))
    lag = _frames(model.lag_s, fps)
    change = velocity_change(xy, lag, fps)
    peaks = contact_frames(change, model.min_velocity_change_mps, _frames(model.peak_window_s, fps))
    rows = candidate_rows(xy, seen, change, peaks, positions, model, fps, field_size)
    probability = model.probability(np.asarray([r["x"] for r in rows], dtype=np.float64)) if rows else np.zeros(0)
    raw_probability = probability.copy()
    stopped = np.zeros(len(rows), dtype=bool)
    activity = np.full(n, np.nan)
    if model.stoppage_span_s is not None or model.dead_ball is not None:
        by_frame = {i: players_at(p) for i, p in positions.items()}
        for centre in range(lag, n - lag):
            before, after = by_frame.get(centre - lag), by_frame.get(centre + lag)
            if before and after:
                activity[centre] = team_speed(before, after, 2 * lag / fps)
    if model.stoppage_span_s is not None and model.stoppage_max_team_speed_mps is not None:
        span = _frames(model.stoppage_span_s, fps)
        for k, row in enumerate(rows):
            if in_stoppage(activity, row["frame"], span, model.stoppage_max_team_speed_mps):
                probability[k] = 0.0
                stopped[k] = True
    touches = decide(rows, probability, model.threshold, _frames(model.merge_s, fps), model.spell_s * fps)
    resolve_keeper_teams(touches, field_size, _frames(KEEPER_FALLBACK_WINDOW_S, fps))
    if model.dead_ball is not None:
        mark_dead_balls(touches, model.dead_ball, rows, activity, timeline, n, field_size, fps)
    hold_possession(touches, n, _frames(model.max_hold_s, fps))
    return {
        "manifest": manifest,
        "fps": fps,
        "n": n,
        "field_size": field_size,
        "timeline": {int(r["aligned_frame_index"]): r for r in timeline},
        "positions": positions,
        "xy": xy,
        "seen": seen,
        "change": change,
        "peaks": peaks,
        "rows": rows,
        "probability": probability,
        "raw_probability": raw_probability,
        "stopped": stopped,
        "touches": touches,
        "lag": lag,
    }


def still_object_frames(run_dir: Path, starts: Mapping[str, int]) -> Dict[str, set]:
    """Aligned frames where each camera's tracker sat on a still object (removed by the static post-filter)."""
    out: Dict[str, set] = {}
    for camera in ("left", "right"):
        path = run_dir / f"ball_tracks_{camera}.json"
        frames = set()
        if path.exists():
            for frame in _load(path).get("frames", []):
                if frame.get("post_filter_rejection_reason") == "static_object":
                    frames.add(int(frame["frame_index"]) - int(starts[camera]))
        out[camera] = frames
    return out


def jumps_near(timeline: Mapping[int, Mapping[str, Any]], frame: int, half: int) -> Dict[str, Any]:
    """Ball jumps (faster than ``JUMP_M_PER_FRAME`` between detections up to 3 frames apart) and changes of camera that
    move the ball over ``SWITCH_STEP_M``, in the fused timeline within +- ``half`` frames."""
    points = [
        (i, timeline[i])
        for i in range(frame - half, frame + half + 1)
        if i in timeline and timeline[i].get("ball_detected") and timeline[i].get("ball_xy_m") is not None
    ]
    jump = switch = 0
    worst = 0.0
    for (a, ra), (b, rb) in zip(points, points[1:]):
        if b - a > 3:
            continue
        step = math.dist(ra["ball_xy_m"], rb["ball_xy_m"])
        per_frame = step / (b - a)
        worst = max(worst, per_frame)
        if per_frame > JUMP_M_PER_FRAME:
            jump += 1
        ca, cb = _camera_of(ra), _camera_of(rb)
        if ca in ("left", "right") and cb in ("left", "right") and ca != cb and step > SWITCH_STEP_M:
            switch += 1
    return {"jumps": jump, "switches": switch, "worst_m_per_frame": round(worst, 2)}


def _players(internals: Mapping[str, Any], frame: int) -> Dict[int, Tuple[float, float, Optional[str]]]:
    return players_at(internals["positions"].get(frame, {}))


def diagnose_window(
    internals: Mapping[str, Any],
    window: Mapping[str, Any],
    events: Sequence[Dict[str, Any]],
    players_by_event: Mapping[str, Optional[int]],
    still: Mapping[str, set],
    model: TouchModel,
    tolerance: int,
) -> Dict[str, Any]:
    fps = internals["fps"]
    lag = internals["lag"]
    xy = internals["xy"]
    timeline = internals["timeline"]
    rows = internals["rows"]
    raw = internals["raw_probability"]
    stopped = internals["stopped"]
    start, end = int(window["start"]), int(window["end"])
    gt = sorted((e for e in events if e["kind"] == "touch"), key=lambda e: e["aligned_frame"])
    stops = sorted(e["aligned_frame"] for e in events if e["kind"] == "stoppage")
    counted_touches = counted(internals["touches"])  # dead-ball touches (dead_ball_filter) are not counted
    run = [t for t in counted_touches if start <= int(t["aligned_frame_index"]) < end]
    pairs = match_in_time([e["aligned_frame"] for e in gt], [int(t["aligned_frame_index"]) for t in run], tolerance)
    matched_gt = {i for i, _ in pairs}
    matched_run = {j for _, j in pairs}
    out: Dict[str, Any] = {"missed": [], "extra": [], "wrong_player": [], "matched": []}
    for i, j in pairs:
        out["matched"].append(
            {
                "label_frame": int(gt[i]["aligned_frame"]),
                "label_team": gt[i]["team"],
                "frame": int(run[j]["aligned_frame_index"]),
                "player": int(run[j]["player_id"]),
                "team": run[j].get("team_id"),
                "labelled_player": players_by_event.get(gt[i]["id"]),
            }
        )
    out["stoppages"] = stops
    out["dead_ball_marked"] = [
        {
            "frame": int(touch["aligned_frame_index"]),
            "player": int(touch["player_id"]),
            "team": touch.get("team_id"),
            "score": touch.get("dead_ball_score"),
        }
        for touch in internals["touches"]
        if touch.get("dead_ball") and start <= int(touch["aligned_frame_index"]) < end
    ]

    # ---- missed labelled touches
    peak_set = set(internals["peaks"])
    row_at = {r["frame"]: k for k, r in enumerate(rows)}
    kept_frames = [int(t["aligned_frame_index"]) for t in counted_touches]
    for i, event in enumerate(gt):
        if i in matched_gt:
            continue
        g = event["aligned_frame"]
        lo, hi = g - tolerance, g + tolerance + 1
        known = float(np.mean(~np.isnan(xy[max(0, lo) : hi, 0])))
        detail: Dict[str, Any] = {"frame": g, "team": event["team"], "ball_known": round(known, 2)}
        if event.get("camera") is not None:
            detail["click"] = {
                "camera": event["camera"],
                "x": event["x"],
                "y": event["y"],
                "frame": int(event.get("pick_frame", g)),
            }
        window_rows = [timeline.get(f) or {} for f in range(lo, hi)]
        rejected_rows = [r for r in window_rows if str(r.get("source") or "").startswith("rejected_")]
        rejected = Counter(r["source"] for r in rejected_rows)
        locked = sorted(c for c in ("left", "right") if any(f in still[c] for f in range(lo, hi)))
        detail["locked_cameras"] = locked
        detail["fusion_rejected"] = dict(rejected)
        labelled = players_by_event.get(event["id"])
        where = None
        if labelled is not None:
            detail["labelled"] = labelled
            at = _players(internals, g)
            if labelled in at:
                where = at[labelled]
                detail["labelled_team"] = where[2]
                detail["labelled_xy_m"] = [round(where[0], 2), round(where[1], 2)]
            else:
                detail["labelled_team"] = "not_in_positions"
        if where is not None and rejected_rows:
            near = [
                math.dist(r.get("ball_xy_m_unclamped") or r["ball_xy_m"], where[:2])
                for r in rejected_rows
                if (r.get("ball_xy_m_unclamped") or r.get("ball_xy_m")) is not None
            ]
            if near:
                detail["rejected_nearest_to_player_m"] = round(min(near), 2)
        if where is not None and not np.isnan(xy[g, 0]):
            detail["ball_to_player_m"] = round(math.dist(xy[g], where[:2]), 2)
        peaks_near = [f for f in range(lo, hi) if f in peak_set]
        cands = [row_at[f] for f in peaks_near if f in row_at]
        if known < 0.5:
            if rejected and detail.get("rejected_nearest_to_player_m", 99.0) < FAR_M:
                cause = "ball_lost:fusion_rejected_real_ball"
            elif locked:
                cause = "ball_lost:camera_on_still_object"
            elif rejected and "rejected_nearest_to_player_m" not in detail:
                cause = "ball_lost:fusion_rejected_unknown"
            else:
                # nothing seen, or only a ghost far from the player was seen (and rejected)
                cause = "ball_lost:not_detected"
        elif not peaks_near:
            cause = "no_contact_peak"
            change = internals["change"][max(0, lo) : hi]
            detail["max_velocity_change_mps"] = None if np.all(np.isnan(change)) else round(float(np.nanmax(change)), 2)
        elif not cands:
            team = detail.get("labelled_team")
            if team is not None and team not in TOUCH_TEAMS:
                cause = "no_player_in_reach:labelled_player_teamless"
            elif detail.get("ball_to_player_m", 0.0) >= FAR_M:
                cause = "no_player_in_reach:ball_far_from_player"
            else:
                cause = "no_player_in_reach:other"
        elif all(stopped[k] for k in cands):
            cause = "stoppage_rule"
        elif max(raw[k] for k in cands if not stopped[k]) < model.threshold:
            cause = "classifier_rejected"
            detail["best_probability"] = round(float(max(raw[k] for k in cands)), 3)
        else:
            marked = [
                t
                for t in internals["touches"]
                if t.get("dead_ball") and abs(int(t["aligned_frame_index"]) - g) <= tolerance
            ]
            near_kept = [f for f in kept_frames if abs(f - g) <= int(round(model.merge_s * fps)) + tolerance]
            cause = "dead_ball_filter" if marked else "merged" if near_kept else "decision_other"
        detail["cause"] = cause
        out["missed"].append(detail)

    # ---- extra run touches
    dead = []
    for s in stops:
        nxt = [e["aligned_frame"] for e in gt if e["aligned_frame"] > s]
        dead.append((s, (nxt[0] - tolerance) if nxt else end))
    matched_run_frames = [(int(run[j]["aligned_frame_index"]), run[j]) for j in matched_run]
    unmatched_gt_frames = [gt[i]["aligned_frame"] for i in range(len(gt)) if i not in matched_gt]
    for j, touch in enumerate(run):
        if j in matched_run:
            continue
        t = int(touch["aligned_frame_index"])
        detail = {
            "frame": t,
            "player": int(touch["player_id"]),
            "team": touch.get("team_id"),
            "probability": touch.get("probability"),
        }
        detail.update(jumps_near(timeline, t, lag + 2))
        near = sorted((abs(f - t), f, other) for f, other in matched_run_frames if abs(f - t) <= DUPLICATE_S * fps)
        if any(a <= t <= b for a, b in dead):
            cause = "dead_ball"
        elif near:
            other = near[0][2]
            if int(other["player_id"]) == int(touch["player_id"]):
                cause = "duplicate:same_player"
            elif other.get("team_id") == touch.get("team_id"):
                cause = "duplicate:teammate"
            else:
                cause = "duplicate:opponent"
        elif any(abs(f - t) <= TIMING_S * fps for f in unmatched_gt_frames):
            cause = "timing"
        elif detail["jumps"] or detail["switches"]:
            cause = "ball_jump"
        else:
            cause = "other"
        detail["cause"] = cause
        out["extra"].append(detail)

    # ---- wrong player on matched touches
    for i, j in pairs:
        event, touch = gt[i], run[j]
        labelled = players_by_event.get(event["id"])
        if labelled is None:
            continue
        run_player = int(touch["player_id"])
        if labelled == run_player:
            continue
        t, g = int(touch["aligned_frame_index"]), int(event["aligned_frame"])
        players_t = _players(internals, t)
        detail = {"frame": t, "label_frame": g, "labelled": labelled, "run_player": run_player}
        ball = xy[t] if not np.isnan(xy[t, 0]) else None
        if labelled not in players_t and labelled not in _players(internals, g):
            cause = "not_tracked"
        elif (
            labelled in players_t
            and run_player in players_t
            and math.dist(players_t[labelled][:2], players_t[run_player][:2]) < SPLIT_M
        ):
            cause = "identity_split"
        else:
            where = players_t.get(labelled) or _players(internals, g).get(labelled)
            d_label = math.dist(where[:2], ball) if ball is not None else None
            detail["labelled_to_ball_m"] = None if d_label is None else round(d_label, 2)
            if d_label is None or d_label >= FAR_M:
                other_closer = False
                for f in range(t - lag, t + lag + 1):
                    row = timeline.get(f) or {}
                    cams = row.get("camera_xy_m") or {}
                    selected = row.get("selected_camera_id")
                    if len(cams) == 2 and selected in cams:
                        other = [c for c in cams if c != selected][0]
                        if math.dist(cams[other], where[:2]) < FAR_M <= math.dist(cams[selected], where[:2]):
                            other_closer = True
                jumps = jumps_near(timeline, t, lag + 2)
                at_label = xy[g] if not np.isnan(xy[g, 0]) else None
                label_near_then = at_label is not None and math.dist(where[:2], at_label) < FAR_M
                if other_closer:
                    cause = "ball_far:fusion_other_camera"
                elif jumps["jumps"] or jumps["switches"]:
                    cause = "ball_far:ball_jump"
                elif label_near_then:
                    cause = "ball_far:timing"
                else:
                    cause = "ball_far:ball_position"
            else:
                labelled_team = players_t.get(labelled, (0, 0, None))[2]
                run_team = touch.get("team_id")
                cause = "teammate" if labelled_team is not None and labelled_team == run_team else "duel"
        detail["cause"] = cause
        out["wrong_player"].append(detail)

    def tally(items: List[Dict[str, Any]]) -> Dict[str, int]:
        return dict(Counter(d["cause"] for d in items).most_common())

    known_player = sum(1 for i, _ in pairs if players_by_event.get(gt[i]["id"]) is not None)
    return {
        "labelled": len(gt),
        "run": len(run),
        "dead_ball_marked": len(out["dead_ball_marked"]),
        "matched": len(pairs),
        "matched_with_known_player": known_player,
        "missed_causes": tally(out["missed"]),
        "extra_causes": tally(out["extra"]),
        "wrong_player_causes": tally(out["wrong_player"]),
        "window": {"start": start, "end": end},
        "events": out,
    }


def diagnose(
    run_dir: Path, pack_dir: Path, model_path: Path = DEFAULT_TOUCH_MODEL_PATH, tolerance: int = 15
) -> Dict[str, Any]:
    model = load_touch_model(model_path)
    pack = _load(pack_dir / "pack.json")
    labels = _load(pack_dir / "labels.json")
    internals = touch_internals(run_dir, model)
    run_align = run_alignment(internals["manifest"])
    shift = int(pack["alignment"]["left_start_frame"]) - run_align["left_start_frame"]
    starts = {"left": run_align["left_start_frame"], "right": run_align["right_start_frame"]}
    still = still_object_frames(run_dir, starts)
    done = set(labels.get("done_windows") or [w["id"] for w in pack["windows"]])
    events = []
    for e in labels["events"]:
        if e["window"] not in done:
            continue
        out = dict(e, aligned_frame=int(e["aligned_frame"]) + shift)
        if "pick_frame" in e:
            out["pick_frame"] = int(e["pick_frame"]) + shift
        events.append(out)
    boxes: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for camera, name in DETECTIONS_FILES.items():
        frames = [e.get("pick_frame", e["aligned_frame"]) + starts[camera] for e in events if e.get("camera") == camera]
        boxes[camera] = person_boxes_at(_load(run_dir / name), frames) if frames else {}

    def resolve(event: Dict[str, Any]) -> Optional[int]:
        frame = event.get("pick_frame", event["aligned_frame"]) + starts[event["camera"]]
        box = clicked_box(boxes[event["camera"]].get(frame, []), event["x"], event["y"])
        return None if box is None else box.get("global_player_id")

    result: Dict[str, Any] = {
        "schema": DIAGNOSIS_SCHEMA,
        "run_dir": str(run_dir),
        "pack_dir": str(pack_dir),
        "model": model.name,
        "tolerance_frames": tolerance,
        "run_touches": len(internals["touches"]),
        "windows": {},
    }
    for window in pack["windows"]:
        if window["id"] not in done:
            continue
        own = [e for e in events if e["window"] == window["id"]]
        players = labelled_players(own, resolve)
        span = {"start": int(window["start_aligned"]) + shift, "end": int(window["end_aligned"]) + shift}
        result["windows"][window["id"]] = diagnose_window(internals, span, own, players, still, model, tolerance)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="One cause per missed touch, extra touch and wrong player.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_TOUCH_MODEL_PATH)
    parser.add_argument("--tolerance-frames", type=int, default=15)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    result = diagnose(args.run_dir, args.pack_dir, args.model, args.tolerance_frames)
    args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for wid, w in result["windows"].items():
        print(wid, {k: w[k] for k in ("labelled", "run", "matched", "matched_with_known_player")})
        print("  missed", w["missed_causes"])
        print("  extra ", w["extra_causes"])
        print("  wrong ", w["wrong_player_causes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
