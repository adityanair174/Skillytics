"""Touch counts per person, as a player would see their own number in the app, against the touch labels.

``evaluate_touch_labels`` compares touches per run row (global id). A row can hold several people over a match, and
one person can be spread over several rows, so a row-level check flatters what a player sees. Here both sides are
counted per person, using the identity labels (``serve_player_identity_labeler``) over the same videos:

- **truth**: each labelled touch's clicked box -> the person on that box's tracklet (camera + local track id;
  tracklets are nearly pure), else the person most labelled on the box's run row within +-60 s. A touch answered
  "same as the previous touch" takes that touch's person;
- **shown**: the run's touches credited to the row the app shows as that person: the row the person's tags name
  (``identity.identity_seeds.player_global_ids``), else the row holding most of the person's labelled crops (the best
  case for an untagged player who finds themselves).

Per person with at least ``min_touches`` labelled: (shown - truth) / truth. Also the share of matched touches whose
run row is that person's shown row. The truth uses each run's own rows where no labelled crop is on the tracklet, so
treat it as an estimate.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.person_touch_counts \\
      --identity-pack data_output/player_tracking_gt/qf1_identity_v1 \\
      --touch-pack data_output/ball_events_gt/qf1_touches_v1 \\
      --run-dir <reanalysed run> [--run-dir ...] --out-json person_touch_counts.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..dead_ball_filter import counted
from .build_player_identity_label_pack import person_boxes_at
from .build_touch_label_pack import run_alignment
from .evaluate_player_identity_labels import match_crops_to_run
from .evaluate_touch_labels import DETECTIONS_FILES, clicked_box, match_in_time

SCHEMA = "person_touch_counts/1"
ROW_WINDOW_S = 60.0


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _summary(errors: Sequence[float]) -> Optional[Dict[str, Any]]:
    if not errors:
        return None
    errs = sorted(abs(e) for e in errors)
    return {
        "players": len(errs),
        "within_25pct": round(sum(e <= 0.25 for e in errs) / len(errs), 3),
        "within_40pct": round(sum(e <= 0.40 for e in errs) / len(errs), 3),
        "median_abs_error": errs[len(errs) // 2],
    }


def score_run(
    run_dir: Path,
    id_pack: Dict[str, Any],
    id_labels: Dict[str, str],
    touch_pack: Dict[str, Any],
    touch_labels: Dict[str, Any],
    min_touches: int = 5,
) -> Dict[str, Any]:
    players = {p for p in id_labels.values() if p.startswith("p")}
    crops = {c["crop_id"]: c for c in id_pack["crops"]}
    by_tracklet: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    for cid, person in id_labels.items():
        crop = crops[cid]
        if crop["local_track_id"] not in (-1, None):
            by_tracklet[(crop["side"], int(crop["local_track_id"]))][person] += 1
    manifest = _load(run_dir / "run_manifest.json")
    fps = float(manifest.get("fps") or 30.0)
    align = run_alignment(manifest)
    starts = {"left": align["left_start_frame"], "right": align["right_start_frame"]}
    shift = int(touch_pack["alignment"]["left_start_frame"]) - align["left_start_frame"]
    done = set(touch_labels.get("done_windows") or [w["id"] for w in touch_pack["windows"]])
    events = []
    for e in touch_labels["events"]:
        if e["window"] in done:
            out = dict(e, aligned_frame=int(e["aligned_frame"]) + shift)
            if "pick_frame" in e:
                out["pick_frame"] = int(e["pick_frame"]) + shift
            events.append(out)
    events.sort(key=lambda e: e["aligned_frame"])
    seeds = ((manifest.get("identity") or {}).get("identity_seeds") or {}).get("player_global_ids") or {}
    crop_frames: Dict[str, List[int]] = defaultdict(list)
    for crop in id_pack["crops"]:
        crop_frames[crop["side"]].append(int(crop["frame_index"]))
    clicked: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    crop_boxes: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for camera, name in DETECTIONS_FILES.items():
        frames = [e.get("pick_frame", e["aligned_frame"]) + starts[camera] for e in events if e.get("camera") == camera]
        payload = _load(run_dir / name)  # one load per camera: clicked boxes and crop boxes together
        clicked[camera] = person_boxes_at(payload, frames)
        crop_boxes[camera] = person_boxes_at(payload, crop_frames[camera])
        del payload
    crop_gid = match_crops_to_run(id_pack["crops"], crop_boxes, 0.5)
    row_people: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    person_rows: Dict[str, Counter] = defaultdict(Counter)
    for cid, person in id_labels.items():
        gid = crop_gid.get(cid)
        if gid is None:
            continue
        row_people[gid].append((int(crops[cid]["frame_index"]), person))
        if person in players:
            person_rows[person][gid] += 1

    def person_of(event: Dict[str, Any]) -> Tuple[Optional[str], str]:
        frame = event.get("pick_frame", event["aligned_frame"]) + starts[event["camera"]]
        box = clicked_box(clicked[event["camera"]].get(frame, []), event["x"], event["y"])
        if box is None:
            return None, "no_box"
        if box.get("local_track_id") is not None:
            votes = by_tracklet.get((event["camera"], int(box["local_track_id"])))
            if votes:
                return votes.most_common(1)[0][0], "tracklet"
        near = Counter(
            p for f, p in row_people.get(box.get("global_player_id"), []) if abs(f - frame) <= ROW_WINDOW_S * fps
        )
        if near:
            return near.most_common(1)[0][0], "row_60s"
        return None, "no_label"

    truth: Dict[str, Optional[str]] = {}
    sources: Counter = Counter()
    previous: Optional[Dict[str, Any]] = None
    for e in events:
        if e["kind"] == "stoppage":
            previous = None
            continue
        if e.get("camera") is not None:
            person, source = person_of(e)
        elif e.get("same_as_previous") and previous is not None:
            person, source = truth.get(previous["id"]), "same_as_previous"
        else:
            person, source = None, "unanswered"
        truth[e["id"]] = person
        sources[source] += 1
        previous = e
    shown_row: Dict[str, Tuple[str, int]] = {}
    for person in players:
        if person in seeds:
            shown_row[person] = ("tagged", int(seeds[person]))
        elif person_rows[person]:
            shown_row[person] = ("untagged_best_row", person_rows[person].most_common(1)[0][0])
    touches = counted(_load(run_dir / "game_analytics.json")["touch_events"])  # as the report counts them
    per: Dict[str, Dict[str, Any]] = {}
    known = credited = 0
    for window in touch_pack["windows"]:
        if window["id"] not in done:
            continue
        a, b = int(window["start_aligned"]) + shift, int(window["end_aligned"]) + shift
        gt = [e for e in events if e["kind"] == "touch" and a <= e["aligned_frame"] < b]
        run = [t for t in touches if a <= int(t["aligned_frame_index"]) < b]
        for i, j in match_in_time([e["aligned_frame"] for e in gt], [int(t["aligned_frame_index"]) for t in run], 15):
            person = truth.get(gt[i]["id"])
            if person not in players:
                continue
            known += 1
            credited += int(shown_row.get(person, ("", -1))[1] == int(run[j]["player_id"]))
        for person, (kind, row) in shown_row.items():
            entry = per.setdefault(person, {"kind": kind, "row": row, "truth": 0, "shown": 0})
            entry["truth"] += sum(1 for e in gt if truth.get(e["id"]) == person)
            entry["shown"] += sum(1 for t in run if int(t["player_id"]) == row)
    scored = {p: d for p, d in sorted(per.items()) if d["truth"] >= min_touches}
    for d in scored.values():
        d["error"] = round((d["shown"] - d["truth"]) / d["truth"], 3)
    return {
        "run_dir": str(run_dir),
        "truth_sources": dict(sources),
        "matched_touches_known_person": known,
        "credited_to_that_persons_row": round(credited / known, 3) if known else None,
        "all_players": _summary([d["error"] for d in scored.values()]),
        "tagged_players": _summary([d["error"] for d in scored.values() if d["kind"] == "tagged"]),
        "untagged_players": _summary([d["error"] for d in scored.values() if d["kind"] != "tagged"]),
        "players": scored,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Touch counts per person against the touch and identity labels.")
    parser.add_argument("--identity-pack", type=Path, required=True)
    parser.add_argument("--touch-pack", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--min-touches", type=int, default=5)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    id_pack = _load(args.identity_pack / "pack.json")
    id_labels = _load(args.identity_pack / "labels.json")["crops"]
    touch_pack = _load(args.touch_pack / "pack.json")
    touch_labels = _load(args.touch_pack / "labels.json")
    result: Dict[str, Any] = {"schema": SCHEMA, "runs": {}}
    for run_dir in args.run_dir:
        scored = score_run(run_dir, id_pack, id_labels, touch_pack, touch_labels, args.min_touches)
        result["runs"][run_dir.name] = scored
        print(run_dir.name, json.dumps({k: v for k, v in scored.items() if k not in ("players", "run_dir")}))
    args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
