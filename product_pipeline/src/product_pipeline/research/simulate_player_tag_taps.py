"""Simulate the player app's tag taps from whole-match identity labels.

Each labelled player plays the app's flow (player_tags.py): they claim the identity that holds most of
their labelled sightings in the first run (Find yourself), the app shows that identity's moments, one
per stretch of the match with back-ups (`select_tag_moments`), and at each moment the player taps the
box that is them, our guess or another box in the crop, or says they aren't there (also when nobody
in the crop is known to be them: a real player could tell, the simulation can't). The taps become
`player_tags/1` files, then `identity_seeds/1` through `build_identity_seeds`, the same path as the
app's tags. Score the seeded run on `labels_untagged.json`.

Who a box is: with `--frames all` (the app's own choice of moments, from every frame) a box is the
player its tracker track was labelled as (the track's labelled crops agree on one player: tracks are
pure, 1 of 187 labelled black/white crops off), and `labels_untagged.json` drops every labelled crop
on a tapped track; with `--frames pack` moments come only from the label pack's frames and a box is its
own crop's label, and only the tapped crops are dropped (how the offline 5-tag study sampled).

    python -m product_pipeline.research.simulate_player_tag_taps \
        --pack-dir data_output/player_tracking_gt/qf1_identity_v1 --run-dir <first run> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from product_pipeline.player_tags import (
    DEFAULT_MOMENT_CONFIG,
    PLAYER_TAGS_SCHEMA,
    build_identity_seeds,
    frames_from_detections,
    select_tag_moments,
)
from product_pipeline.research.build_player_identity_label_pack import DETECTIONS_FILES, _load_json
from product_pipeline.research.evaluate_player_identity_labels import iou
from product_pipeline.research.serve_player_identity_labeler import SPECIAL_LABELS

Box = Tuple[float, ...]


def _key(box: Sequence[float]) -> Box:
    return tuple(round(float(v), 1) for v in box)


def crops_by_box(
    pack: Dict[str, Any], frames_by_camera: Dict[str, Dict[int, Dict[str, Any]]], iou_min: float = 0.5
) -> Dict[Tuple[str, int, Box], Dict[str, Any]]:
    """(camera, frame_index, box) of a run's person -> the pack crop of that box (greedy IoU match)."""
    crops: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for crop in pack["crops"]:
        crops[(crop["side"], int(crop["frame_index"]))].append(crop)
    out: Dict[Tuple[str, int, Box], Dict[str, Any]] = {}
    for (camera, index), frame_crops in crops.items():
        people = frames_by_camera.get(camera, {}).get(index, {"people": []})["people"]
        pairs = sorted(
            (
                (iou(crop["bbox_xyxy"], person["bbox_xyxy"]), ci, pi)
                for ci, crop in enumerate(frame_crops)
                for pi, person in enumerate(people)
            ),
            reverse=True,
        )
        used_c, used_p = set(), set()
        for overlap, ci, pi in pairs:
            if overlap < iou_min:
                break
            if ci in used_c or pi in used_p:
                continue
            used_c.add(ci)
            used_p.add(pi)
            out[(camera, index, _key(people[pi]["bbox_xyxy"]))] = {**frame_crops[ci], "track": people[pi]["track"]}
    return out


class Truth:
    """Who a box is, and which labelled crops a tap on it uses up."""

    def __init__(
        self,
        labels: Dict[str, Any],
        crops: Dict[Tuple[str, int, Box], Dict[str, Any]],
        *,
        by_track: bool,
        agree_min: float = 2.0 / 3.0,
    ) -> None:
        self.by_track = by_track
        roster = {row["id"] for row in labels["roster"]}
        self.crop_label = {key: labels["crops"].get(crop["crop_id"]) for key, crop in crops.items()}
        self.crops = crops
        track_votes: Dict[Tuple[str, Any], Counter] = defaultdict(Counter)
        self.track_crops: Dict[Tuple[str, Any], List[str]] = defaultdict(list)
        for (camera, _index, _box), crop in crops.items():
            if crop["track"] is None:
                continue
            self.track_crops[(camera, crop["track"])].append(crop["crop_id"])
            label = labels["crops"].get(crop["crop_id"])
            if label is not None:
                track_votes[(camera, crop["track"])][label] += 1
        self.track_label: Dict[Tuple[str, Any], str] = {}
        for track, votes in track_votes.items():
            label, count = votes.most_common(1)[0]
            if label in roster and count >= agree_min * sum(votes.values()):
                self.track_label[track] = label

    def who(self, camera: str, index: int, person: Dict[str, Any]) -> Optional[str]:
        if self.by_track:
            return self.track_label.get((camera, person["track"]))
        label = self.crop_label.get((camera, index, _key(person["bbox_xyxy"])))
        return None if label in SPECIAL_LABELS else label

    def used_crops(self, camera: str, index: int, person: Dict[str, Any]) -> List[str]:
        if self.by_track:
            return list(self.track_crops.get((camera, person["track"]), []))
        crop = self.crops.get((camera, index, _key(person["bbox_xyxy"])))
        return [crop["crop_id"]] if crop else []


def claimed_identities(
    truth: Truth, frames_by_camera: Dict[str, Dict[int, Dict[str, Any]]], labels: Dict[str, Any]
) -> Dict[str, Tuple[int, float]]:
    """player -> (the first run's identity holding most of their labelled crops, its share)."""
    counts: Dict[str, Counter] = defaultdict(Counter)
    for (camera, index, box), crop in truth.crops.items():
        label = labels["crops"].get(crop["crop_id"])
        person = next(p for p in frames_by_camera[camera][index]["people"] if _key(p["bbox_xyxy"]) == box)
        if label and label not in SPECIAL_LABELS and person["gid"] is not None:
            counts[label][person["gid"]] += 1
    return {
        player: (gids.most_common(1)[0][0], round(gids.most_common(1)[0][1] / sum(gids.values()), 3))
        for player, gids in counts.items()
    }


def simulate(
    truth: Truth,
    frames_by_camera: Dict[str, Dict[int, Dict[str, Any]]],
    claimed: Dict[str, Tuple[int, float]],
    *,
    players: Sequence[str],
    duration_s: float,
    frame_size: Tuple[int, int],
    moment_config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Set[str]]:
    """(player_tags/1 documents, per-player tap log, labelled crops the taps used up)."""
    documents, log, used = [], {}, set()
    for player in players:
        if player not in claimed:
            log[player] = {"claimed_gid": None, "slots": []}
            continue
        gid, share = claimed[player]
        slots = select_tag_moments(
            frames_by_camera, gid, duration_s=duration_s, frame_size=frame_size, config=moment_config
        )
        tags, not_here, slot_log = [], [], []
        for slot in slots:
            answers = []
            for moment in slot["moments"]:
                camera, index = moment["camera"], moment["frame_index"]
                by_box = {_key(p["bbox_xyxy"]): p for p in frames_by_camera[camera][index]["people"]}
                people = [by_box[_key(box)] for box in moment["people"]]
                mine = [i for i, person in enumerate(people) if truth.who(camera, index, person) == player]
                if moment["guess"] in mine:
                    choice, answer = moment["guess"], "guess_right"
                elif mine:
                    choice, answer = mine[0], "tapped_other"
                else:
                    not_here.append(moment["id"])
                    answers.append({"moment": moment["id"], "answer": "not_here"})
                    continue
                tags.append(
                    {
                        "camera": camera,
                        "frame_index": index,
                        "bbox_xyxy": moment["people"][choice],
                        "t": moment["t"],
                        "moment": moment["id"],
                    }
                )
                used.update(truth.used_crops(camera, index, people[choice]))
                answers.append({"moment": moment["id"], "answer": answer})
                break
            slot_log.append({"slot": slot["slot"], "answers": answers})
        documents.append(
            {
                "schema": PLAYER_TAGS_SCHEMA,
                "match_id": "qf1",
                "player": player,
                "tags": tags,
                "not_here": not_here,
                "updated_at_utc": "2026-10-31T00:00:00+00:00",
            }
        )
        log[player] = {"claimed_gid": gid, "claimed_share": share, "slots": slot_log}
    return documents, log, used


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True, help="The first run, whose identities players claim.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frames", choices=("all", "pack"), default="all", help="Where moments may come from.")
    parser.add_argument("--slots", type=int, default=int(DEFAULT_MOMENT_CONFIG["slots"]))
    parser.add_argument("--backups", type=int, default=int(DEFAULT_MOMENT_CONFIG["backups"]))
    parser.add_argument("--crop-heights", type=float, default=float(DEFAULT_MOMENT_CONFIG["crop_heights"]))
    parser.add_argument("--rank", choices=("track_length", "height"), default=DEFAULT_MOMENT_CONFIG["rank"])
    parser.add_argument("--adoption", type=float, default=1.0, help="Share of the roster that taps (random draw).")
    parser.add_argument("--draw", type=int, default=0, help="Random draw of the tapping players.")
    args = parser.parse_args(argv)

    pack = _load_json(args.pack_dir / "pack.json")
    labels = _load_json(args.labels_json or args.pack_dir / "labels.json")
    roster = sorted(row["id"] for row in labels["roster"])
    players = roster
    if args.adoption < 1.0:
        players = sorted(random.Random(args.draw).sample(roster, max(1, round(args.adoption * len(roster)))))
    pack_frames: Dict[str, set] = defaultdict(set)
    for crop in pack["crops"]:
        pack_frames[crop["side"]].add(int(crop["frame_index"]))
    frames_by_camera = {}
    for side in ("left", "right"):
        payload = _load_json(args.run_dir / DETECTIONS_FILES[side])
        frames_by_camera[side] = frames_from_detections(payload, None if args.frames == "all" else pack_frames[side])
        del payload
    truth = Truth(labels, crops_by_box(pack, frames_by_camera), by_track=args.frames == "all")
    claimed = claimed_identities(truth, frames_by_camera, labels)
    # Only a box the labels say who it is can be a moment's guess (the simulated player couldn't
    # answer the rest); everyone stays in the picture.
    unknown = 0
    for camera, frames in frames_by_camera.items():
        for index, frame in frames.items():
            for person in frame["people"]:
                if person["gid"] is not None and truth.who(camera, index, person) is None:
                    person["gid"] = None
                    unknown += 1
    duration_s = min(pack["frame_count"][s] / pack["fps"][s] for s in ("left", "right"))
    frame = pack["frames"][0]
    documents, log, used = simulate(
        truth,
        frames_by_camera,
        claimed,
        players=players,
        duration_s=duration_s,
        frame_size=(int(frame["width"]), int(frame["height"])),
        moment_config={
            "slots": args.slots,
            "backups": args.backups,
            "crop_heights": args.crop_heights,
            "rank": args.rank,
        },
    )
    seeds, report = build_identity_seeds(documents, duration_s=duration_s)

    out = args.out_dir
    (out / "tags").mkdir(parents=True, exist_ok=True)
    for doc in documents:
        (out / "tags" / f"{doc['player']}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out / "seeds.json").write_text(json.dumps(seeds, indent=1), encoding="utf-8")
    untagged = {**labels, "crops": {c: v for c, v in labels["crops"].items() if c not in used}}
    (out / "labels_untagged.json").write_text(json.dumps(untagged), encoding="utf-8")
    answers = Counter(a["answer"] for row in log.values() for s in row["slots"] for a in s["answers"])
    summary = {
        "frames": args.frames,
        "players_tapping": len(players),
        "players_with_tags": report["players"],
        "tags": report["tag_count"],
        "tags_per_player": dict(sorted(Counter(len(d["tags"]) for d in documents).items())),
        "answers": dict(answers),
        "moments_shown": sum(answers.values()),
        "labelled_crops_used_up": len(used),
        "labelled_tracks": len(truth.track_label) if truth.by_track else None,
        "boxes_not_offered_unknown_truth": unknown,
        "seeds_report": report,
        "duration_s": round(duration_s, 1),
        "slots": args.slots,
        "backups": args.backups,
        "crop_heights": args.crop_heights,
        "rank": args.rank,
        "adoption": args.adoption,
        "draw": args.draw,
    }
    (out / "taps.json").write_text(json.dumps({"summary": summary, "players": log}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
