"""Re-run the team step of a finished run with ``touch_team_min_observations`` on, and check the touch teams.

``team_detection`` gives no team to split-off pieces of a player's track (under 15% presence), so the touch stage
cannot credit them; with ``touch_team_min_observations`` they get a team for the touch stage only (benchmark playbook
round 26). This re-runs ``detect_teams`` on a bundle (colours are sampled again from the match videos, a few minutes
a camera), checks the core players' teams come out as in the run, and writes ``team_identification.json`` with the
``touch_team_map`` to a new folder whose other files link to the run, so ``touch_harness`` and ``reanalyse_touches``
read the touch teams. With a ``diagnose_ball_events`` output, the touch teams are checked against the labels' team
for every split-off row someone clicked.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.touch_teams \\
      --run-dir <bundle> --out-dir <new bundle> --min-observations 8 [--diag diag_<run>_<pack>.json ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..goalkeeper_schedule import compute_goalkeeper_schedule
from ..team_detection import detect_teams
from .team_errors import label_to_run_teams

TRACK_MAP_INTS = {"global_player_id", "left_track_id", "right_track_id", "left_frames", "right_frames", "match_count"}


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_global_track_map(path: Path) -> List[Dict[str, Any]]:
    """``global_track_map.csv`` as ``run_game`` hands it to ``detect_teams``."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: Dict[str, Any] = {}
            for key, value in row.items():
                value = (value or "").strip()
                if value == "":
                    parsed[key] = None
                elif key in TRACK_MAP_INTS:
                    parsed[key] = int(float(value))
                elif key == "median_distance_m":
                    parsed[key] = float(value)
                else:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def person_tracks_only(detections: Mapping[str, Any]) -> Dict[str, Any]:
    """The fields the colour sampler reads, so two cameras' detections fit in memory together."""
    keep = ("class_name", "local_track_id", "bbox_xyxy", "score")
    return {
        "camera_id": detections.get("camera_id"),
        "frames": [
            {
                "frame_index": frame.get("frame_index"),
                "tracks": [
                    {k: t.get(k) for k in keep} for t in frame.get("tracks", []) if t.get("class_name") == "person"
                ],
            }
            for frame in detections.get("frames", [])
        ],
    }


def check_against_labels(
    touch_team_map: Mapping[int, str], matched: Sequence[Mapping[str, Any]], team_of_row: Mapping[int, Optional[str]]
) -> Dict[str, Any]:
    """For split-off rows (no team in the run) clicked as the toucher: does their touch team match the labels'?"""
    to_run = label_to_run_teams(matched)
    votes: Dict[int, Counter] = {}
    for m in matched:
        row = m.get("labelled_player")
        if row is not None and team_of_row.get(int(row)) is None:
            votes.setdefault(int(row), Counter())[to_run[m["label_team"]]] += 1
    out = {"rows": len(votes), "teamed": 0, "right": 0, "wrong": 0, "touches_right": 0, "touches_wrong": 0}
    for row, counts in votes.items():
        team = touch_team_map.get(row)
        if team is None:
            continue
        out["teamed"] += 1
        labelled = counts.most_common(1)[0][0]
        out["right" if team == labelled else "wrong"] += 1
        out["touches_right"] += counts.get(team, 0)
        out["touches_wrong"] += sum(v for k, v in counts.items() if k != team)
    return out


def rerun(run_dir: Path, min_observations: int) -> Dict[str, Any]:
    manifest = _load(run_dir / "run_manifest.json")
    settings, inputs = manifest["settings"], manifest["inputs"]
    team_cfg = dict(settings["team_detection"], touch_team_min_observations=int(min_observations))
    saved = _load(run_dir / "team_identification.json")
    field_length = float((manifest.get("field") or {})["length_m"])
    detections = {
        cam: person_tracks_only(_load(run_dir / f"detections_{cam}_tracks.json")) for cam in ("left", "right")
    }
    field_map = _load(run_dir / "field_map_timeline.json")
    schedule = compute_goalkeeper_schedule(
        field_map,
        field_length,
        goal_zone_depth_m=float(team_cfg["goal_zone_depth_m"]),
        window_frames=int(team_cfg.get("goalkeeper_window_frames", 150)),
        min_window_dwell_ratio=float(team_cfg.get("goalkeeper_min_window_dwell_ratio", 0.4)),
        min_window_zone_frames=int(team_cfg.get("goalkeeper_min_window_zone_frames", 30)),
    )
    seeds = saved.get("team_seeds_path")
    return detect_teams(
        left_detections=detections["left"],
        right_detections=detections["right"],
        left_video=Path(inputs["left_video"]),
        right_video=Path(inputs["right_video"]),
        global_track_map=load_global_track_map(run_dir / "global_track_map.csv"),
        team_seeds_path=Path(seeds) if seeds not in (None, "auto") else seeds,
        player_metrics=_load(run_dir / "player_metrics.json"),
        polished_field_map_timeline=_load(run_dir / "field_map_timeline_polished.json"),
        config=team_cfg,
        field_length_m=field_length,
        full_field_map_timeline=field_map,
        goalkeeper_schedule=schedule,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Re-run the team step with touch teams for split-off rows.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="New bundle: the run's files linked, teams new.")
    parser.add_argument("--min-observations", type=int, default=8)
    parser.add_argument("--diag", type=Path, action="append", default=[], help="diagnose_ball_events outputs.")
    args = parser.parse_args(argv)
    result = rerun(args.run_dir, args.min_observations)
    if result.get("status") != "ok":
        raise SystemExit(f"team step did not run: {result.get('status')}")
    saved = _load(args.run_dir / "team_identification.json")
    before = {int(k): v for k, v in (saved.get("team_map") or {}).items()}
    after = {int(k): v for k, v in (result.get("team_map") or {}).items()}
    changed = {
        gid: (before.get(gid), after.get(gid)) for gid in set(before) | set(after) if before.get(gid) != after.get(gid)
    }
    touch_team_map = {int(k): v for k, v in (result.get("touch_team_map") or {}).items()}
    team_of_row = {int(r["global_player_id"]): r.get("team_id") for r in _load(args.run_dir / "player_metrics.json")}
    checks = {}
    for path in args.diag:
        diag = _load(path)
        for window_id, window in diag["windows"].items():
            checks[f"{path.stem}:{window_id}"] = check_against_labels(
                touch_team_map, window["events"]["matched"], team_of_row
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for source in args.run_dir.iterdir():
        target = args.out_dir / source.name
        if source.name != "team_identification.json" and not target.exists():
            target.symlink_to(source.resolve())
    (args.out_dir / "team_identification.json").write_text(json.dumps(result, default=float), encoding="utf-8")
    summary = {
        "core_teams_changed": {str(k): v for k, v in changed.items()},
        "touch_team_count": len(touch_team_map),
        "touch_team_candidates": (result.get("summary") or {}).get("touch_team_candidates"),
        "label_checks": checks,
    }
    (args.out_dir / "touch_teams_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
