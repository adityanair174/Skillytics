"""Translate a team-seeds JSON between two runs with different global identities.

Any re-association (identity-mode change, calibration change) renumbers global
player ids, invalidating existing seed files. This maps each seeded old global
id to the new global id that covers the same tracker-local tracks:

    old gid -> old left/right local ids (old bundle global_track_map.csv)
            -> new gid observed on those locals (new bundle detections carry
               source_local_track_id after a de-cross split)

An old local that split across several new identities migrates to the one with
the most frames; the printed report shows that dominance ratio so ambiguous
migrations (impure seeds) are visible.

Usage:
    python scripts/migrate_team_seeds.py \
        --old-run output/<old_bundle> --new-run output/<new_bundle> \
        --seeds <old_seeds.json> --out <new_seeds.json>
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def _old_gid_to_source_locals(run_dir: Path) -> Dict[int, Dict[str, set]]:
    """old gid -> {camera: set of ORIGINAL tracker local ids}.

    Read from the detections (which carry both source_local_track_id and
    global_player_id per track), NOT from global_track_map.csv: the CSV's
    member ids live in post-split id space, which only matches the new run's
    source ids by coincidence when both runs split identically.
    """
    out: Dict[int, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for camera in ("left", "right"):
        path = run_dir / f"detections_{camera}_tracks.json"
        with path.open("r", encoding="utf-8") as f:
            detections = json.load(f)
        for frame in detections.get("frames", []):
            for track in frame.get("tracks", []):
                if str(track.get("class_name", "")).lower() != "person":
                    continue
                gid = track.get("global_player_id")
                source = track.get("source_local_track_id", track.get("local_track_id"))
                if gid is None or source is None:
                    continue
                out[int(gid)][camera].add(int(source))
    return out


def _source_local_to_new_gids(detections_json: Path) -> Dict[int, Counter]:
    with detections_json.open("r", encoding="utf-8") as f:
        detections = json.load(f)
    out: Dict[int, Counter] = defaultdict(Counter)
    for frame in detections.get("frames", []):
        for track in frame.get("tracks", []):
            if str(track.get("class_name", "")).lower() != "person":
                continue
            gid = track.get("global_player_id")
            if gid is None:
                continue
            source = track.get("source_local_track_id", track.get("local_track_id"))
            if source is None:
                continue
            out[int(source)][int(gid)] += 1
    return out


def migrate(old_run: Path, new_run: Path, seeds_path: Path, out_path: Path) -> Dict[str, Any]:
    old_map = _old_gid_to_source_locals(old_run)
    new_by_camera = {
        "left": _source_local_to_new_gids(new_run / "detections_left_tracks.json"),
        "right": _source_local_to_new_gids(new_run / "detections_right_tracks.json"),
    }
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))

    report: List[Dict[str, Any]] = []

    def _translate(old_gid: int) -> int | None:
        votes: Counter = Counter()
        for camera, local_ids in old_map.get(int(old_gid), {}).items():
            for local_id in local_ids:
                votes.update(new_by_camera[camera].get(int(local_id), Counter()))
        if not votes:
            report.append({"old_gid": int(old_gid), "new_gid": None, "dominance": None})
            return None
        (new_gid, frames), total = votes.most_common(1)[0], sum(votes.values())
        report.append(
            {"old_gid": int(old_gid), "new_gid": int(new_gid), "dominance": round(frames / total, 3)}
        )
        return int(new_gid)

    def _translate_list(values: Any) -> List[int]:
        translated = [_translate(int(v)) for v in (values or [])]
        return sorted({v for v in translated if v is not None})

    migrated: Dict[str, Any] = {
        "match_label": f"{seeds.get('match_label', 'match')}_migrated",
        "team_a_global_ids": _translate_list(seeds.get("team_a_global_ids")),
        "team_b_global_ids": _translate_list(seeds.get("team_b_global_ids")),
        "goalkeeper_global_ids": _translate_list(seeds.get("goalkeeper_global_ids")),
        "non_player_global_ids": _translate_list(seeds.get("non_player_global_ids")),
    }
    holdouts = seeds.get("holdout_labels") or {}
    if holdouts:
        migrated["holdout_labels"] = {
            label: _translate_list(ids) for label, ids in holdouts.items()
        }

    # An id must not sit in two lists after migration (fragments of different
    # old seeds can land on one new identity); drop later-list duplicates.
    seen: set = set()
    for key in ("team_a_global_ids", "team_b_global_ids", "goalkeeper_global_ids", "non_player_global_ids"):
        migrated[key] = [gid for gid in migrated[key] if gid not in seen and not seen.add(gid)]
    for label, ids in (migrated.get("holdout_labels") or {}).items():
        migrated["holdout_labels"][label] = [gid for gid in ids if gid not in seen and not seen.add(gid)]

    out_path.write_text(json.dumps(migrated, indent=2), encoding="utf-8")
    return {"out": str(out_path), "seeds": migrated, "mapping": report}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = migrate(args.old_run, args.new_run, args.seeds, args.out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
