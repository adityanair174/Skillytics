"""Player tags: from a player tapping themselves in the app to identity seeds.

After "Yes, that's me" the player app shows a few moments of the identity the player claimed
(`select_tag_moments`): one per stretch of the match, each one camera frame cropped around that
identity's box with every person in the crop outlined. The player taps themselves (our guess, or
whoever is really them) or says they aren't there, which brings up a back-up moment from the same
stretch. A tap is a tag: the camera, its frame index and the tapped person's box, which is the
pipeline's own detection, so it resolves to its person track exactly
(`associate_global_reid._resolve_seed_tags`).

The app keeps one `player_tags/1` file per player per match (on the device, and in the app's tag
store). `build_identity_seeds` turns a match's files into `identity_seeds/1` for
`run_game --identity-seeds`; a box two players both tagged is dropped from both. `refinish` sends
the match's finish job again with the seeds (`live_slices.seeded_finish_job`).

    python -m product_pipeline.player_tags seeds --tags DIR_OR_S3_PREFIX --out seeds.json
    python -m product_pipeline.player_tags refinish --match s3://bucket/matches/ground/match --seeds seeds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .associate_global_reid import IDENTITY_SEEDS_SCHEMA, _box_iou, load_identity_seeds

PLAYER_TAGS_SCHEMA = "player_tags/1"
TAG_MOMENTS_SCHEMA = "player_tag_moments/1"

# One moment per stretch of the match (offline on QF-1: 5 tags spread over the match 0.85, 3 tags
# 0.78, tags from the first minutes only 0.60-0.64), and up to `backups` more per stretch for when the
# player isn't the one we guessed. Moments use clear boxes: the whole player in the frame, tall enough
# to recognise, barely overlapping anyone, on the identity's longest tracks first. The crop is
# `crop_heights` box heights tall.
DEFAULT_MOMENT_CONFIG: Dict[str, Any] = {
    "slots": 5,
    "backups": 2,
    "min_height_px": 60.0,
    "edge_margin_px": 24.0,
    "max_overlap_iou": 0.05,
    "crop_heights": 6.0,
    "crop_aspect": 4.0 / 3.0,
    "min_crop_width_px": 480.0,
    "same_track_gap_s": 20.0,
    "rank": "track_length",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---- moments the app shows ------------------------------------------------------------------------
def frames_from_detections(
    payload: Dict[str, Any], frames: Optional[Iterable[int]] = None
) -> Dict[int, Dict[str, Any]]:
    """frame_index -> {"t": seconds, "people": [{"bbox_xyxy", "gid", "track"}]} for one camera's
    detections payload (`detections_<side>_tracks.json` after the identity step): every person box,
    with its global id when it has one. `frames` keeps only those frame indexes."""
    wanted = set(frames) if frames is not None else None
    fps = float((payload.get("video_meta") or {}).get("fps") or 30.0)
    out: Dict[int, Dict[str, Any]] = {}
    for frame in payload.get("frames", []):
        if not isinstance(frame, dict) or frame.get("frame_index") is None:
            continue
        index = int(frame["frame_index"])
        if wanted is not None and index not in wanted:
            continue
        people = [
            {
                "bbox_xyxy": [float(v) for v in track["bbox_xyxy"]],
                "gid": None if track.get("global_player_id") is None else int(track["global_player_id"]),
                "track": track.get("local_track_id"),
            }
            for track in frame.get("tracks", [])
            if isinstance(track, dict)
            and str(track.get("class_name", "person")).lower() == "person"
            and track.get("bbox_xyxy") is not None
        ]
        t = frame.get("timestamp_s")
        out[index] = {"t": float(t) if t is not None else index / fps, "people": people}
    return out


def _crop_around(box: Sequence[float], frame_size: Tuple[int, int], cfg: Dict[str, Any]) -> List[int]:
    width, height = frame_size
    aspect = float(cfg["crop_aspect"])
    crop_h = max((box[3] - box[1]) * float(cfg["crop_heights"]), float(cfg["min_crop_width_px"]) / aspect)
    crop_w = crop_h * aspect
    if crop_w > width:
        crop_w, crop_h = float(width), width / aspect
    if crop_h > height:
        crop_w, crop_h = height * aspect, float(height)
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    x0 = min(max(cx - crop_w / 2.0, 0.0), width - crop_w)
    y0 = min(max(cy - crop_h / 2.0, 0.0), height - crop_h)
    return [int(round(x0)), int(round(y0)), int(round(x0 + crop_w)), int(round(y0 + crop_h))]


def _overlaps(box: Sequence[float], crop: Sequence[float]) -> bool:
    return box[2] > crop[0] and box[0] < crop[2] and box[3] > crop[1] and box[1] < crop[3]


def select_tag_moments(
    frames_by_camera: Dict[str, Dict[int, Dict[str, Any]]],
    gid: int,
    *,
    duration_s: float,
    frame_size: Tuple[int, int] = (1920, 1080),
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """The moments the app shows for identity `gid`: one list per stretch of the match (`slots`
    equal stretches of `duration_s`), the first moment, then up to `backups` more. Only clear boxes
    count, and with `rank` "track_length" a box on the identity's longest track comes first (a tag
    names its whole track: a long one names more of the player and gives a steadier appearance),
    the tallest box among them; with "height", the tallest box.

    A back-up comes from another of the identity's tracks when one is clear in that stretch (a
    track is either the player or not, so another moment of the same track usually asks the same
    question again), else from the same track at least `same_track_gap_s` away. Each moment is
    {"id", "slot", "camera", "frame_index", "t", "crop_xyxy", "people": [box, ...], "guess": index
    of the identity's box in people}; boxes are in the camera's pixels. Stretches with no clear box
    of the identity have no moments.
    """
    cfg = {**DEFAULT_MOMENT_CONFIG, **(config or {})}
    width, height = frame_size
    track_frames: Dict[Tuple[str, Any], int] = defaultdict(int)
    if cfg["rank"] == "track_length":
        for camera, frames in frames_by_camera.items():
            for frame in frames.values():
                for person in frame["people"]:
                    if person["gid"] == gid:
                        track_frames[(camera, person["track"])] += 1
    slots = max(1, int(cfg["slots"]))
    margin = float(cfg["edge_margin_px"])
    candidates: Dict[int, List[Tuple[float, str, int, Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for camera in sorted(frames_by_camera):
        for index, frame in frames_by_camera[camera].items():
            people = frame["people"]
            for person in people:
                if person["gid"] != gid:
                    continue
                x0, y0, x1, y1 = person["bbox_xyxy"]
                if y1 - y0 < float(cfg["min_height_px"]):
                    continue
                if x0 <= margin or y0 <= margin / 2 or x1 >= width - margin or y1 >= height - margin / 2:
                    continue  # cut by the frame edge: not the whole player
                overlap = max(
                    (_box_iou(person["bbox_xyxy"], other["bbox_xyxy"]) for other in people if other is not person),
                    default=0.0,
                )
                if overlap >= float(cfg["max_overlap_iou"]):
                    continue
                slot = min(slots - 1, max(0, int(frame["t"] / max(float(duration_s), 1e-6) * slots)))
                candidates[slot].append((y1 - y0, camera, index, frame, person))

    out: List[Dict[str, Any]] = []
    for slot in range(slots):
        ranked = sorted(
            candidates.get(slot, []), key=lambda c: (-track_frames[(c[1], c[4]["track"])], -c[0], c[1], c[2])
        )
        picked: List[Tuple[float, str, int, Dict[str, Any], Dict[str, Any]]] = []
        for pass_ in ("new_track", "gap"):
            for cand in ranked:
                if len(picked) >= 1 + int(cfg["backups"]):
                    break
                if any(cand is p for p in picked):
                    continue
                track = (cand[1], cand[4]["track"])
                same = [p for p in picked if (p[1], p[4]["track"]) == track]
                if pass_ == "new_track" and same:
                    continue
                if any(abs(cand[3]["t"] - p[3]["t"]) < float(cfg["same_track_gap_s"]) for p in same):
                    continue
                picked.append(cand)
        moments = []
        for rank, (_h, camera, index, frame, person) in enumerate(picked):
            crop = _crop_around(person["bbox_xyxy"], frame_size, cfg)
            people = [p for p in frame["people"] if _overlaps(p["bbox_xyxy"], crop)]
            people.sort(key=lambda p: (p["bbox_xyxy"][0], p["bbox_xyxy"][1]))
            moments.append(
                {
                    "id": f"{gid}-{slot + 1}{'abcdefgh'[rank]}",
                    "slot": slot,
                    "camera": camera,
                    "frame_index": int(index),
                    "t": round(float(frame["t"]), 2),
                    "crop_xyxy": crop,
                    "people": [[round(v, 1) for v in p["bbox_xyxy"]] for p in people],
                    "guess": next(i for i, p in enumerate(people) if p is person),
                }
            )
        if moments:
            out.append(
                {
                    "slot": slot,
                    "start_s": round(slot * float(duration_s) / slots, 1),
                    "end_s": round((slot + 1) * float(duration_s) / slots, 1),
                    "moments": moments,
                }
            )
    return out


# ---- the app's tag files --------------------------------------------------------------------------
def load_player_tags(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one player's tags for one match: {"schema": "player_tags/1", "match_id": m, "player":
    id, "tags": [{"camera": "left"|"right", "frame_index": n, "bbox_xyxy": [x1, y1, x2, y2], "t":
    seconds, "moment": id}], "not_here": [moment ids], "updated_at_utc": iso}. "t" and "moment" are
    optional. Returns the normalised document."""
    if not isinstance(payload, dict) or payload.get("schema") != PLAYER_TAGS_SCHEMA:
        raise ValueError(f"player tags must have schema {PLAYER_TAGS_SCHEMA!r}")
    match_id = str(payload.get("match_id") or "").strip()
    player = str(payload.get("player") or "").strip()
    if not match_id or not player:
        raise ValueError("player tags need a match_id and a player")
    # The seeds loader checks each tag's camera, frame index and box.
    seeds = load_identity_seeds(
        {"schema": IDENTITY_SEEDS_SCHEMA, "players": [{"player": player, "tags": payload.get("tags") or []}]}
    )
    tags = []
    for raw, tag in zip(payload.get("tags") or [], seeds[player]):
        if raw.get("t") is not None and not isinstance(raw["t"], (int, float)):
            raise ValueError(f"bad tag time for {player}: {raw!r}")
        tags.append(
            {
                **tag,
                **({"t": float(raw["t"])} if raw.get("t") is not None else {}),
                **({"moment": str(raw["moment"])} if raw.get("moment") else {}),
            }
        )
    return {
        "schema": PLAYER_TAGS_SCHEMA,
        "match_id": match_id,
        "player": player,
        "tags": tags,
        "not_here": [str(m) for m in payload.get("not_here") or []],
        "updated_at_utc": str(payload.get("updated_at_utc") or ""),
    }


def _same_box(a: Dict[str, Any], b: Dict[str, Any], iou_min: float) -> bool:
    return (
        a["camera"] == b["camera"]
        and a["frame_index"] == b["frame_index"]
        and _box_iou(a["bbox_xyxy"], b["bbox_xyxy"]) >= iou_min
    )


def build_identity_seeds(
    documents: Iterable[Dict[str, Any]],
    *,
    match_id: Optional[str] = None,
    duration_s: Optional[float] = None,
    min_tags: int = 3,
    same_box_iou: float = 0.5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A match's `player_tags/1` files -> (`identity_seeds/1` payload, report).

    One file per player: of several, the latest `updated_at_utc` counts. A player's repeated box is
    kept once. A box two players both tagged is dropped from both (one of them is wrong, and a
    wrong tag names a track after the wrong player). The report lists players with fewer than
    `min_tags` tags and, given `duration_s`, players whose tags span less than half the match
    (tags must span the match: offline, tags from the first minutes alone did much worse). Players
    left with no tags are left out.
    """
    latest: Dict[str, Dict[str, Any]] = {}
    matches = set()
    for raw in documents:
        doc = load_player_tags(raw)
        if match_id is not None and doc["match_id"] != match_id:
            continue
        matches.add(doc["match_id"])
        held = latest.get(doc["player"])
        if held is None or doc["updated_at_utc"] >= held["updated_at_utc"]:
            latest[doc["player"]] = doc
    if len(matches) > 1:
        raise ValueError(f"tags from more than one match {sorted(matches)}: pass match_id")

    tags: Dict[str, List[Dict[str, Any]]] = {}
    repeated = 0
    for player, doc in latest.items():
        kept: List[Dict[str, Any]] = []
        for tag in doc["tags"]:
            if any(_same_box(tag, other, same_box_iou) for other in kept):
                repeated += 1
            else:
                kept.append(tag)
        tags[player] = kept

    conflicts: List[Dict[str, Any]] = []
    dropped: Dict[str, set] = defaultdict(set)
    players = sorted(tags)
    for i, a in enumerate(players):
        for b in players[i + 1 :]:
            for ia, tag_a in enumerate(tags[a]):
                for ib, tag_b in enumerate(tags[b]):
                    if _same_box(tag_a, tag_b, same_box_iou):
                        dropped[a].add(ia)
                        dropped[b].add(ib)
                        conflicts.append(
                            {"camera": tag_a["camera"], "frame_index": tag_a["frame_index"], "players": [a, b]}
                        )

    rows = []
    few, one_sided = [], []
    for player in players:
        keep = [tag for index, tag in enumerate(tags[player]) if index not in dropped[player]]
        if not keep:
            continue
        if len(keep) < int(min_tags):
            few.append(player)
        times = [tag["t"] for tag in keep if "t" in tag]
        if duration_s and len(times) == len(keep) and max(times) - min(times) < 0.5 * float(duration_s):
            one_sided.append(player)
        rows.append(
            {
                "player": player,
                "tags": [
                    {"camera": t["camera"], "frame_index": t["frame_index"], "bbox_xyxy": t["bbox_xyxy"]} for t in keep
                ],
            }
        )
    payload = {"schema": IDENTITY_SEEDS_SCHEMA, "players": rows}
    load_identity_seeds(payload)  # what run_game will read
    report = {
        "match_id": next(iter(matches), match_id),
        "players": len(rows),
        "tag_count": sum(len(row["tags"]) for row in rows),
        "repeated_tag_count": repeated,
        "conflicts": conflicts,
        "players_below_min_tags": few,
        "players_tags_within_half_the_match": one_sided,
    }
    return payload, report


# ---- reading tag files ----------------------------------------------------------------------------
def _read_tag_documents(sources: Sequence[str], endpoint_url: Optional[str], profile: Optional[str]) -> List[Dict]:
    documents: List[Dict[str, Any]] = []
    s3 = None
    for source in sources:
        if source.startswith("s3://"):
            from .job_worker import parse_s3_uri

            if s3 is None:
                import boto3

                session = boto3.Session(profile_name=profile) if profile else boto3.Session()
                s3 = session.client("s3", endpoint_url=endpoint_url) if endpoint_url else session.client("s3")
            bucket, prefix = parse_s3_uri(source)
            token = None
            while True:
                extra = {"ContinuationToken": token} if token else {}
                listing = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, **extra)
                for row in listing.get("Contents", []):
                    if row["Key"].endswith(".json"):
                        body = s3.get_object(Bucket=bucket, Key=row["Key"])["Body"].read()
                        documents.append(json.loads(body))
                if not listing.get("IsTruncated"):
                    break
                token = listing.get("NextContinuationToken")
        else:
            path = Path(source)
            files = sorted(path.glob("*.json")) if path.is_dir() else [path]
            documents += [json.loads(file.read_text(encoding="utf-8")) for file in files]
    return documents


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Player tags from the app -> identity seeds -> the finish again.")
    sub = parser.add_subparsers(dest="command", required=True)

    seeds = sub.add_parser("seeds", help="Build identity_seeds/1 from a match's player_tags/1 files.")
    seeds.add_argument(
        "--tags", nargs="+", required=True, help="Files, folders or s3:// prefixes (R2 with --endpoint-url)."
    )
    seeds.add_argument("--endpoint-url", default=None, help="S3 API endpoint of the tag store (Cloudflare R2).")
    seeds.add_argument("--profile", default=None, help="AWS-style credentials profile for the tag store.")
    seeds.add_argument("--match-id", default=None)
    seeds.add_argument("--duration-s", type=float, default=None, help="Match length, to flag tags within one half.")
    seeds.add_argument("--min-tags", type=int, default=3)
    seeds.add_argument("--out", type=Path, required=True)

    refinish = sub.add_parser("refinish", help="Send a live match's finish job again with identity seeds.")
    refinish.add_argument("--match", required=True, help="s3://bucket/<match base> (holds live/state.json).")
    refinish.add_argument("--seeds", type=Path, required=True)
    refinish.add_argument("--queue-url", default=None, help="Where to send it when state.json names no finish queue.")
    refinish.add_argument("--region", default=None)
    refinish.add_argument("--send", action="store_true", help="Upload the seeds and send the job (default: print it).")

    args = parser.parse_args(argv)
    if args.command == "seeds":
        documents = _read_tag_documents(args.tags, args.endpoint_url, args.profile)
        payload, report = build_identity_seeds(
            documents, match_id=args.match_id, duration_s=args.duration_s, min_tags=args.min_tags
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=1))
        return 0

    import boto3

    from .gpu.live_slices import requeue_finish_with_seeds
    from .job_worker import parse_s3_uri

    bucket, base = parse_s3_uri(args.match)
    seeds_payload = json.loads(args.seeds.read_text(encoding="utf-8"))
    load_identity_seeds(seeds_payload)
    s3 = boto3.client("s3", region_name=args.region)
    sqs = boto3.client("sqs", region_name=args.region) if args.send else None

    def send(job: Dict[str, Any], queue_url: Optional[str]) -> str:
        target = queue_url or args.queue_url
        if not target:
            raise SystemExit("state.json names no finish queue: pass --queue-url")
        return str(sqs.send_message(QueueUrl=target, MessageBody=json.dumps(job))["MessageId"])

    result = requeue_finish_with_seeds(s3, bucket, base.rstrip("/"), seeds_payload, send if args.send else None)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
