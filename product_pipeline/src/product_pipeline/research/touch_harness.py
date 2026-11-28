"""Score what-if changes to the touch stage on the labelled windows in seconds.

The touch stage reads a 0.7 GB positions file and a 40 MB ball timeline per match, and the scorer reads 1.8 GB of
person boxes to resolve the who-touched-it clicks. Both are done once and cached:

- ``build_run_cache``: the touch stage's inputs and intermediate results for one finished run (ball track, contact
  peaks, scored candidates, team activity), each frame's players (position, team) and the fused timeline's flags,
  as compact arrays in one pickle;
- ``build_label_cache``: one label pack's events, shifted to the run's frames, and the person boxes at the clicked
  frames.

A variant is a function of the run cache returning touch events like ``touch_detection.detect_touches``.
``score_windows`` runs ``game_analytics.compute_game_analytics`` on them and scores each labelled window with the
official scorer (``evaluate_touch_labels.score_touch_labels``) in a scratch bundle that links the run's manifest and
player metrics. ``production_touches`` reproduces the pipeline's touches exactly (checked by a test).

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.touch_harness \\
      --run-dir output/aws_pilot/qf2_auto_teams --pack-dir data_output/ball_events_gt/qf2_touches_v3 \\
      --cache-dir <scratch>/cache
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..dead_ball_filter import dead_ball_features
from ..game_analytics import compute_game_analytics
from ..touch_detection import (
    DEFAULT_TOUCH_MODEL_PATH,
    KEEPER_FALLBACK_WINDOW_S,
    TouchModel,
    _frames,
    decide,
    hold_possession,
    load_touch_model,
    resolve_keeper_teams,
    team_speed,
    touch_model_summary,
)
from .build_player_identity_label_pack import person_boxes_at
from .build_touch_label_pack import run_alignment
from .diagnose_ball_events import touch_internals
from .evaluate_touch_labels import DETECTIONS_FILES, score_touch_labels

TEAM_CODES = {None: 0, "team_a": 1, "team_b": 2, "goalkeeper": 3}
TEAM_NAMES = {0: None, 1: "team_a", 2: "team_b", 3: "goalkeeper", 4: "other"}
SOURCE_CODES = {None: 0, "detection": 1, "prediction": 2}
REJECTED_CODE = 3  # any rejected_* source: the fused timeline refused a camera's ball
DECISION_CODES = {
    None: 0,
    "left_only": 1,
    "right_only": 2,
    "fused_agree": 3,
    "higher_score_agreement": 4,
    "higher_score_disagreement": 5,
}


def _team_code(team: Any) -> int:
    return TEAM_CODES.get(team, 4)


def build_run_cache(run_dir: Path, model: TouchModel) -> Dict[str, Any]:
    internals = touch_internals(run_dir, model)
    n = internals["n"]
    timeline = internals["timeline"]
    detected = np.zeros(n, dtype=bool)
    source = np.zeros(n, dtype=np.int8)
    decision = np.zeros(n, dtype=np.int8)
    clamp_m = np.zeros(n, dtype=np.float32)
    raw_xy = np.full((n, 2), np.nan, dtype=np.float32)
    for i in range(n):
        row = timeline.get(i)
        if not row:
            continue
        detected[i] = bool(row.get("ball_detected"))
        src = str(row.get("source") or "")
        source[i] = REJECTED_CODE if src.startswith("rejected_") else SOURCE_CODES.get(row.get("source"), 0)
        decision[i] = DECISION_CODES.get(row.get("fusion_decision"), 0)
        clamp_m[i] = float(row.get("projection_clamp_distance_m") or 0.0)
        xy = row.get("ball_xy_m_unclamped") or row.get("ball_xy_m")
        if xy is not None:
            raw_xy[i] = xy
    frames, gids, xs, ys, teams = [], [], [], [], []
    for i, players in internals["positions"].items():
        acc: Dict[int, List[Any]] = {}
        for p in players.get("players", []):
            gid = p.get("global_player_id")
            if gid is None or gid < 0 or p.get("x_m") is None:
                continue
            entry = acc.setdefault(int(gid), [0.0, 0.0, 0, p.get("team_id")])
            entry[0] += float(p["x_m"])
            entry[1] += float(p["y_m"])
            entry[2] += 1
        for gid, (sx, sy, k, team) in acc.items():
            frames.append(i)
            gids.append(gid)
            xs.append(sx / k)
            ys.append(sy / k)
            teams.append(_team_code(team))
    order = np.argsort(np.asarray(frames, dtype=np.int64), kind="stable")
    pos_frame = np.asarray(frames, dtype=np.int32)[order]
    return {
        "run_dir": str(run_dir),
        "model": model.name,
        "manifest": internals["manifest"],
        "fps": internals["fps"],
        "n": n,
        "field_size": internals["field_size"],
        "lag": internals["lag"],
        "xy": internals["xy"],
        "seen": internals["seen"],
        "change": internals["change"],
        "peaks": list(internals["peaks"]),
        "rows": [{k: v for k, v in r.items()} for r in internals["rows"]],
        "raw_probability": internals["raw_probability"],
        "stopped": internals["stopped"],
        "detected": detected,
        "source": source,
        "decision": decision,
        "clamp_m": clamp_m,
        "raw_xy": raw_xy,
        "pos_frame": pos_frame,
        "pos_gid": np.asarray(gids, dtype=np.int32)[order],
        "pos_xy": np.stack([np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)], axis=1)[order],
        "pos_team": np.asarray(teams, dtype=np.int8)[order],
        "pos_start": np.searchsorted(pos_frame, np.arange(n + 1)),
        "production_touch_count": len(internals["touches"]),
    }


def players_in_frame(cache: Mapping[str, Any], frame: int) -> Dict[int, Tuple[float, float, Optional[str]]]:
    """``touch_detection.players_at`` for one frame, from the cache."""
    if frame < 0 or frame >= cache["n"]:
        return {}
    a, b = int(cache["pos_start"][frame]), int(cache["pos_start"][frame + 1])
    return {
        int(cache["pos_gid"][k]): (
            float(cache["pos_xy"][k, 0]),
            float(cache["pos_xy"][k, 1]),
            TEAM_NAMES[int(cache["pos_team"][k])],
        )
        for k in range(a, b)
    }


def finish_touches(
    cache: Mapping[str, Any], touches: List[Dict[str, Any]], model: TouchModel, extra: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Keeper teams and possession holds, as ``detect_touches`` ends."""
    fps, n = cache["fps"], cache["n"]
    resolve_keeper_teams(touches, cache["field_size"], _frames(KEEPER_FALLBACK_WINDOW_S, fps))
    hold_possession(touches, n, _frames(model.max_hold_s, fps))
    return {
        "touch_events": touches,
        "contact_peaks": len(cache["peaks"]),
        "candidates": len(cache["rows"]),
        "candidates_in_stoppages": int(np.sum(cache["stopped"])),
        "model": {**touch_model_summary(model, fps), **(extra or {})},
    }


def team_activity(cache: Dict[str, Any]) -> np.ndarray:
    """The teams' median speed at each frame, as ``detect_touches`` computes it (kept in the cache once computed)."""
    if cache.get("activity") is None:
        n, lag, fps = cache["n"], cache["lag"], cache["fps"]
        activity = np.full(n, np.nan)
        for i in range(lag, n - lag):
            before, after = players_in_frame(cache, i - lag), players_in_frame(cache, i + lag)
            if before and after:
                activity[i] = team_speed(before, after, 2 * lag / fps)
        cache["activity"] = activity
    return cache["activity"]


def camera_positions_of(cache: Dict[str, Any]) -> Dict[int, Any]:
    """Each frame's per-camera ball positions (``camera_xy_m``); older caches read them from the run's timeline."""
    if cache.get("camera_xy") is None:
        timeline = json.loads((Path(cache["run_dir"]) / "ball_timeline.json").read_text(encoding="utf-8"))
        cache["camera_xy"] = {
            int(r["aligned_frame_index"]): r["camera_xy_m"]
            for r in timeline
            if r.get("camera_xy_m") and len(r["camera_xy_m"]) == 2
        }
    return cache["camera_xy"]


def production_touches(cache: Dict[str, Any], model: TouchModel) -> Dict[str, Any]:
    """The pipeline's decision on the cached candidates: identical to ``detect_touches`` (dead-ball marks included
    when the model has its dead-ball model)."""
    probability = np.where(cache["stopped"], 0.0, cache["raw_probability"])
    fps = cache["fps"]
    touches = decide(cache["rows"], probability, model.threshold, _frames(model.merge_s, fps), model.spell_s * fps)
    extra: Dict[str, Any] = {}
    if model.dead_ball is not None and touches:
        resolve_keeper_teams(touches, cache["field_size"], _frames(KEEPER_FALLBACK_WINDOW_S, fps))
        X = dead_ball_features(
            touches,
            cache["rows"],
            team_activity(cache),
            cache["raw_xy"],
            camera_positions_of(cache),
            cache["field_size"],
            fps,
        )
        scores = model.dead_ball.scores(X, [int(t["aligned_frame_index"]) for t in touches], fps)
        for touch, score in zip(touches, scores):
            touch["dead_ball"] = bool(score > model.dead_ball.threshold)
            touch["dead_ball_score"] = round(float(score), 4)
        extra["dead_ball_touches"] = int(sum(1 for t in touches if t["dead_ball"]))
    return finish_touches(cache, touches, model, extra)


def build_label_cache(pack_dir: Path, run_dir: Path) -> Dict[str, Any]:
    pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    labels = json.loads((pack_dir / "labels.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    align = run_alignment(manifest)
    starts = {"left": align["left_start_frame"], "right": align["right_start_frame"]}
    shift = int(pack["alignment"]["left_start_frame"]) - align["left_start_frame"]
    done = set(labels.get("done_windows") or [w["id"] for w in pack["windows"]])
    touches = [e for e in labels["events"] if e["window"] in done and e["kind"] == "touch"]
    boxes: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for camera, name in DETECTIONS_FILES.items():
        frames = [
            int(e.get("pick_frame", e["aligned_frame"])) + shift + starts[camera]
            for e in touches
            if e.get("camera") == camera
        ]
        payload = json.loads((run_dir / name).read_text(encoding="utf-8"))
        boxes[camera] = person_boxes_at(payload, frames) if frames else {}
        del payload
    return {"pack_dir": str(pack_dir), "pack": pack, "labels": labels, "boxes": boxes, "windows": sorted(done)}


def _scratch_bundle(cache: Mapping[str, Any], scratch: Path) -> Path:
    scratch.mkdir(parents=True, exist_ok=True)
    run_dir = Path(cache["run_dir"])
    for name in ("run_manifest.json", "player_metrics.json"):
        link = scratch / name
        if not link.exists():
            link.symlink_to((run_dir / name).resolve())
    return scratch


def score_windows(
    cache: Mapping[str, Any],
    label_caches: Sequence[Mapping[str, Any]],
    touches: Dict[str, Any],
    scratch: Path,
    ball_timeline: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Every labelled window of these packs, scored by the official scorer on these touches."""
    team_map = _team_map(cache)
    analytics = compute_game_analytics(
        ball_timeline=ball_timeline or _thin_timeline(cache),
        field_map_timeline={"frames": []},
        team_map=team_map,
        fps=cache["fps"],
        touches=touches,
    )
    bundle = _scratch_bundle(cache, scratch)
    (bundle / "game_analytics.json").write_text(json.dumps(analytics), encoding="utf-8")
    out: Dict[str, Dict[str, Any]] = {}
    for lc in label_caches:
        name = Path(lc["pack_dir"]).name
        for window in lc["windows"]:
            out[f"{name}:{window}"] = score_touch_labels(
                lc["pack"], lc["labels"], bundle, windows=[window], boxes_by_camera=lc["boxes"]
            )
    return out


def _thin_timeline(cache: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Only what ``compute_game_analytics`` reads from the ball timeline (which frames had the ball)."""
    return [
        {"aligned_frame_index": int(i), "ball_detected": bool(d), "ball_xy_m": None}
        for i, d in enumerate(cache["detected"])
    ]


def _team_map(cache: Mapping[str, Any]) -> Dict[int, str]:
    path = Path(cache["run_dir"]) / "team_identification.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(g): str(t) for g, t in (payload.get("analytics_team_map") or {}).items() if t is not None}


def headline(score: Mapping[str, Any]) -> Dict[str, Any]:
    """The numbers the gates read, from one window's score."""
    t, pk, po = score["touches"], score["passes_and_tackles"], score["possession"]
    return {
        "labelled": t["labelled"],
        "run": t["run"],
        "touch_count_error": round((t["run"] - t["labelled"]) / t["labelled"], 3) if t["labelled"] else None,
        "found": t["recall"],
        "real": t["precision"],
        "pass_count_error": pk.get("pass_count_error"),
        "completion_gap": None
        if pk.get("labelled_completion_pct") is None or pk.get("run_completion_pct") is None
        else round(abs(pk["labelled_completion_pct"] - pk["run_completion_pct"]), 1),
        "tackles": [pk["labelled"]["tackles"], pk["run"]["tackles"]],
        "right_player": score["player"].get("right_player_rate"),
        "possession_call": [po.get("labelled_call"), po.get("run_call")],
        "pass_count_error_known": (pk.get("known_players") or {}).get("pass_count_error"),
        "teams": {
            letter: {
                "touch_count_error": (score.get("team_totals") or {}).get(letter, {}).get("touch_count_error"),
                "pass_count_error": (score.get("team_totals") or {}).get(letter, {}).get("pass_count_error"),
                "pass_count_error_known": (score.get("team_totals") or {})
                .get(letter, {})
                .get("pass_count_error_known_players"),
                "completion_gap": (score.get("team_totals") or {}).get(letter, {}).get("completion_gap_points"),
                "completion_gap_known": (score.get("team_totals") or {})
                .get(letter, {})
                .get("completion_gap_points_known_players"),
                "tackles_won": [
                    (score.get("team_totals") or {}).get(letter, {}).get("labelled", {}).get("tackles_won"),
                    (score.get("team_totals") or {}).get(letter, {}).get("run", {}).get("tackles_won"),
                ],
            }
            for letter in ("A", "B")
        },
        "checks": score["proposed_bar"]["checks"],
    }


def load_or_build(path: Path, build: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:  # pragma: no cover - file caching
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    payload = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the touch harness caches and score the production touches.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pack-dir", type=Path, action="append", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_TOUCH_MODEL_PATH)
    args = parser.parse_args(argv)
    model = load_touch_model(args.model)
    run_name = args.run_dir.name
    cache = load_or_build(args.cache_dir / f"run_{run_name}.pkl", lambda: build_run_cache(args.run_dir, model))
    labels = [
        load_or_build(
            args.cache_dir / f"labels_{run_name}_{p.name}.pkl", lambda p=p: build_label_cache(p, args.run_dir)
        )
        for p in args.pack_dir
    ]
    touches = production_touches(cache, model)
    print(f"{run_name}: {len(touches['touch_events'])} touches (pipeline {cache['production_touch_count']})")
    scores = score_windows(cache, labels, touches, args.cache_dir / f"scratch_{run_name}")
    for key, score in scores.items():
        print(key, json.dumps(headline(score)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
