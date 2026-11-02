"""Export a Skillytics run as the player app's match bundle.

Everything the app shows comes from saved pipeline artifacts:

* positions  -- ``field_map_timeline_polished.json`` (trusted, fused, metres)
* metrics    -- ``player_metrics.json`` from the metrics-fix recompute
* statuses   -- ``product_pipeline.post_game_report.build_post_game_report``,
                i.e. the pipeline's own gate engine, never app-side guesses
* imagery    -- frames and crops cut from the run's own input clips
* tag moments -- ``product_pipeline.player_tags.select_tag_moments``: a few camera
                crops per player, spread over the match, where a player taps
                themselves after "Yes, that's me" (the taps become identity seeds)

One preview assumption is supported and is always recorded in the bundle:
``--assume-calibration-validated`` treats calibration accuracy as validated.
Under the shipped 0.4.0 contract a run without held-out calibration evidence
is withheld in full; this flag shows what the experience looks like once that
evidence exists. It never upgrades anything else.

Run from the repository root:

    .vision/bin/python player-app/scripts/export_match_bundle.py \
        --assume-calibration-validated
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "product_pipeline" / "src"))

from product_pipeline.player_tags import TAG_MOMENTS_SCHEMA, frames_from_detections, select_tag_moments  # noqa: E402
from product_pipeline.post_game_report import build_post_game_report  # noqa: E402

BUNDLE_SCHEMA = "skillytics_player_app_bundle/0.1.0"
SAMPLE_STEP = 3  # 30 fps -> 10 Hz
MIN_CLAIM_BBOX_H = 55.0
MOMENTS_PER_PLAYER = 3
MOMENT_SIZE = (200, 250)  # width, height of each portrait crop
CLAIM_MAX_WIDTH = 1600
TAG_CROP_MAX_WIDTH = 720
FRAME_W, FRAME_H = 1920, 1080

# Pitch markings for the 37.25 x 27.75 m ground, from
# product_pipeline/calibration/field_profile_game4_pose_2026-06-14.json.
FIELD_MARKINGS = {
    "halfway_x_m": 18.625,
    "goal_width_m": 3.5,
    "goal_centre_y_m": 13.875,
}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def player_rows(player_metrics: Any) -> list[dict[str, Any]]:
    if isinstance(player_metrics, list):
        return player_metrics
    return list(player_metrics.get("players") or [])


def build_report(metrics_dir: Path, assume_calibration_validated: bool) -> tuple[dict[str, Any], list[dict[str, str]]]:
    run_manifest = read_json(metrics_dir / "run_manifest.json")
    assumptions: list[dict[str, str]] = []
    if assume_calibration_validated:
        run_manifest = copy.deepcopy(run_manifest)
        quality = run_manifest.setdefault("distance_quality", {})
        quality["calibration_accuracy_validation"] = {"validated": True, "status": "preview_assumed"}
        assumptions.append(
            {
                "code": "calibration_accuracy_validated_assumed",
                "text": (
                    "This run's calibration has no held-out accuracy evidence, so the shipped "
                    "0.4.0 contract withholds every distance and speed. The preview treats it as "
                    "validated; Game 4's pose-recovered calibration passes that check, so a re-run "
                    "on it is expected to unlock these numbers."
                ),
            }
        )
    visuals_manifest_path = metrics_dir / "analytics_visuals" / "analytics_visuals_manifest.json"
    report = build_post_game_report(
        run_manifest=run_manifest,
        player_metrics=read_json(metrics_dir / "player_metrics.json"),
        game_analytics=read_json(metrics_dir / "game_analytics.json"),
        analytics_visuals_manifest=read_json(visuals_manifest_path) if visuals_manifest_path.is_file() else None,
    )
    return report, assumptions


def entity_roles(rows: list[dict[str, Any]], confirmed: set[int]) -> dict[int, dict[str, Any]]:
    """Map every global id to the role the app may show. Ids never reach the UI."""
    roles: dict[int, dict[str, Any]] = {}
    for row in rows:
        gid = int(row["global_player_id"])
        team = row.get("team_id")
        if gid in confirmed:
            role = "player"
        elif team == "goalkeeper":
            role = "keeper"
        elif team == "non_player":
            role = "official"
        elif team in ("team_a", "team_b"):
            role = "player_unreported"
        else:
            role = "unknown"
        roles[gid] = {
            "role": role,
            "team": team if team in ("team_a", "team_b") else None,
            "observed_s": row.get("observed_time_s"),
        }
    return roles


def sample_tracks(timeline: dict[str, Any], roles: dict[int, dict[str, Any]]) -> tuple[dict[int, list], int]:
    frames = timeline["frames"]
    n_samples = (len(frames) + SAMPLE_STEP - 1) // SAMPLE_STEP
    tracks: dict[int, list] = defaultdict(lambda: [None] * n_samples)
    for sample_index, frame_index in enumerate(range(0, len(frames), SAMPLE_STEP)):
        for entry in frames[frame_index]["players"]:
            gid = int(entry["global_player_id"])
            if gid not in roles:
                continue
            # Decimetres keep the bundle small; the app treats every position as an estimate anyway.
            tracks[gid][sample_index] = [round(entry["x_m"] * 10), round(entry["y_m"] * 10)]
    return dict(tracks), n_samples


def sample_ball(ball_timeline: list[dict[str, Any]], n_samples: int) -> list:
    samples: list = [None] * n_samples
    for sample_index, frame_index in enumerate(range(0, len(ball_timeline), SAMPLE_STEP)):
        entry = ball_timeline[frame_index]
        if not entry.get("ball_detected") or not entry.get("ball_xy_m"):
            continue
        x_m, y_m = entry["ball_xy_m"]
        measured = 1 if entry.get("source") == "detection" else 0
        samples[sample_index] = [round(x_m * 10), round(y_m * 10), measured]
    return samples


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def boxes_by_frame(global_tracks: dict[str, Any]) -> dict[int, dict[str, list[dict[str, Any]]]]:
    """aligned frame -> camera -> on-field detections carrying a global id."""
    out: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for frame in global_tracks["frames"]:
        aligned = int(frame["aligned_frame_index"])
        for track in frame["tracks"]:
            gid = track.get("global_player_id")
            if gid is None or track.get("field_role") != "on_field_player":
                continue
            out[aligned][track["camera_id"]].append(
                {
                    "gid": int(gid),
                    "bbox": [float(v) for v in track["bbox_xyxy"]],
                    "frame_index": int(track["frame_index"]),
                }
            )
    return out


def isolation(box: dict[str, Any], others: list[dict[str, Any]]) -> float:
    return max((iou(box["bbox"], other["bbox"]) for other in others if other is not box), default=0.0)


def choose_claim_frame(boxes: dict, selectable: set[int]) -> tuple[int, str]:
    best_score, best = -1.0, (0, "left")
    for aligned in range(30, max(boxes) - 30, 5):
        for camera, dets in boxes[aligned].items():
            clear = [
                d
                for d in dets
                if d["gid"] in selectable
                and d["bbox"][3] - d["bbox"][1] >= MIN_CLAIM_BBOX_H
                and isolation(d, dets) < 0.08
            ]
            score = len(clear) + 0.15 * len(dets) + 0.002 * sum(d["bbox"][3] - d["bbox"][1] for d in clear)
            if score > best_score:
                best_score, best = score, (aligned, camera)
    return best


def choose_moments(boxes: dict, gid: int) -> list[dict[str, Any]]:
    candidates = []
    for aligned, cameras in boxes.items():
        for camera, dets in cameras.items():
            for det in dets:
                height = det["bbox"][3] - det["bbox"][1]
                x0, y0, x1, y1 = det["bbox"]
                # Portraits need the whole player: skip boxes touching the frame edge.
                inside = x0 > 24 and x1 < FRAME_W - 24 and y0 > 12 and y1 < FRAME_H - 12
                if det["gid"] == gid and height >= 60 and inside and isolation(det, dets) < 0.05:
                    candidates.append((aligned, camera, det, height))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])
    chunks = np.array_split(np.arange(len(candidates)), MOMENTS_PER_PLAYER)
    moments = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        aligned, camera, det, _ = max((candidates[i] for i in chunk), key=lambda item: item[3])
        moments.append({"aligned": aligned, "camera": camera, "frame_index": det["frame_index"], "bbox": det["bbox"]})
    return moments


def read_frames(video: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    frames: dict[int, np.ndarray] = {}
    index = 0
    last = max(wanted) if wanted else -1
    while index <= last:
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = image
        index += 1
    capture.release()
    missing = wanted - frames.keys()
    if missing:
        raise RuntimeError(f"{video.name}: could not decode frames {sorted(missing)[:5]}")
    return frames


def portrait_crop(image: np.ndarray, bbox: list[float]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    crop_h = max((y1 - y0) * 1.7, 120.0)
    crop_w = crop_h * MOMENT_SIZE[0] / MOMENT_SIZE[1]
    h, w = image.shape[:2]
    left = int(np.clip(cx - crop_w / 2, 0, w - crop_w))
    top = int(np.clip(cy - crop_h / 2, 0, h - crop_h))
    patch = image[top : top + int(crop_h), left : left + int(crop_w)]
    return cv2.resize(patch, MOMENT_SIZE, interpolation=cv2.INTER_AREA)


def kit_colour(image: np.ndarray, bbox: list[float]) -> str | None:
    """Majority kit colour from the torso band: red, blue or black; None when it is unclear."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    height, width = y1 - y0, x1 - x0
    torso = image[y0 + int(height * 0.22) : y0 + int(height * 0.5), x0 + int(width * 0.25) : x1 - int(width * 0.25)]
    if torso.size == 0:
        return None
    b, g, r = (torso[..., i].astype(int) for i in range(3))
    red = np.mean((r > g + 40) & (r > b + 30))
    blue = np.mean((b > r + 30) & (b > g + 5))
    if max(red, blue) >= 0.12:
        return "red" if red > blue else "blue"
    # a dark shirt (Game 2's opponents): mostly near-black, no strong colour
    black = np.mean((np.maximum(np.maximum(r, g), b) < 70) & (np.abs(r - b) < 25))
    return "black" if black >= 0.45 else None


def majority(votes: list[str | None]) -> tuple[str | None, float]:
    clear = [v for v in votes if v]
    if not clear:
        return None, 0.0
    colour = max(set(clear), key=clear.count)
    return colour, clear.count(colour) / len(clear)


def kit_review(
    player_votes: dict[int, list[str | None]], team_of: dict[int, str]
) -> tuple[dict[str, dict[str, Any]], set[int]]:
    """Name each team by its kit and flag players whose own kit contradicts their team label.

    A flagged player keeps their metrics in the pipeline, but the app will not let anyone
    claim them or colour them by team until a person checks the label.
    """
    flagged: set[int] = set()
    team_kit: dict[str, str | None] = {}
    for team in ("team_a", "team_b"):
        votes = [v for gid, vs in player_votes.items() if team_of.get(gid) == team for v in vs]
        team_kit[team], _ = majority(votes)
    for gid, votes in player_votes.items():
        colour, share = majority(votes)
        expected = team_kit.get(team_of.get(gid, ""))
        if colour and expected and colour != expected and share >= 0.6 and sum(1 for v in votes if v) >= 2:
            flagged.add(gid)
    names: dict[str, dict[str, Any]] = {}
    for team in ("team_a", "team_b"):
        votes = [v for gid, vs in player_votes.items() if team_of.get(gid) == team and gid not in flagged for v in vs]
        colour, share = majority(votes)
        if colour == "black" and share >= 0.7:
            # the app colours teams red or blue; a dark kit is named but drawn neutral
            names[team] = {"name": "Black shirts", "kit": None, "kit_confidence": round(share, 2)}
        elif colour and share >= 0.7:
            names[team] = {"name": f"{colour.capitalize()} bibs", "kit": colour, "kit_confidence": round(share, 2)}
        else:
            names[team] = {"name": "Team A" if team == "team_a" else "Team B", "kit": None, "kit_confidence": None}
    return names, flagged


def identity_of(run_dir: Path) -> dict[str, Any]:
    """Which identities this bundle's keys are: `run` changes whenever the run does (a claim made on
    another run's keys must be made again), and `tagged` maps each player named by their own tags
    (`run_game --identity-seeds`, player ids from the app's tag store) to their key."""
    manifest = read_json(run_dir / "run_manifest.json")
    seeds = (manifest.get("identity") or {}).get("identity_seeds") or {}
    return {
        "run": f"{run_dir.name}@{manifest.get('created_at_utc', '')}",
        "tagged": {player: f"p{gid}" for player, gid in sorted((seeds.get("player_global_ids") or {}).items())},
    }


def write_tag_moments(
    out: Path, match_id: str, run: str, duration_s: float, slots_by_gid: dict[int, list], images: dict, keys: set[str]
) -> int:
    """`tag_moments.json` and one crop per moment under `tags/`, for the players the app can claim."""
    (out / "tags").mkdir(parents=True, exist_ok=True)
    players: dict[str, list] = {}
    for gid, slots in sorted(slots_by_gid.items()):
        if f"p{gid}" not in keys or not slots:
            continue
        for slot in slots:
            for moment in slot["moments"]:
                x0, y0, x1, y1 = moment["crop_xyxy"]
                crop = images[moment["camera"]][moment["frame_index"]][y0:y1, x0:x1]
                scale = min(1.0, TAG_CROP_MAX_WIDTH / crop.shape[1])
                crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), cv2.INTER_AREA)
                moment["image"] = f"tags/{moment['id']}.jpg"
                cv2.imwrite(str(out / moment["image"]), crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        players[f"p{gid}"] = slots
    doc = {
        "schema": TAG_MOMENTS_SCHEMA,
        "match_id": match_id,
        "run": run,
        "duration_s": duration_s,
        "frame": [FRAME_W, FRAME_H],
        "players": players,
    }
    (out / "tag_moments.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    return sum(len(slot["moments"]) for slots in players.values() for slot in slots)


def public_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep only what a player-facing client needs; withheld values are already null."""
    keep = ("status", "value", "unit", "user_message", "reason_codes")
    out: dict[str, Any] = {}
    for key, payload in metrics.items():
        entry = {k: payload[k] for k in keep if k in payload}
        if key == "speed_zones":
            entry.update({k: payload.get(k) for k in ("walk_m", "jog_m", "run_m", "sprint_m")})
        if key in ("accel_efforts", "decel_efforts"):
            entry["observed_time_s"] = payload.get("observed_time_s")
        if key == "passing":
            entry.update({k: payload.get(k) for k in ("attempts", "completed", "accuracy_pct")})
        out[key] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "output/game4_prokick_90s_production_v3")
    parser.add_argument(
        "--metrics-dir", type=Path, default=REPO_ROOT / "output/game4_prokick_90s_production_v3_metricsfix"
    )
    parser.add_argument("--left-video", type=Path, default=REPO_ROOT / "data/test_clips/game4_cam0_53s_to_223s.mp4")
    parser.add_argument("--right-video", type=Path, default=REPO_ROOT / "data/test_clips/game4_cam1_53s_to_223s.mp4")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "player-app/public/data/game4")
    parser.add_argument("--match-id", default="game4")
    parser.add_argument("--title", default="Game 4")
    parser.add_argument("--assume-calibration-validated", action="store_true")
    parser.add_argument(
        "--no-tag-moments", action="store_true", help="Leave out the moments players tag themselves in."
    )
    args = parser.parse_args(argv)

    report, assumptions = build_report(args.metrics_dir, args.assume_calibration_validated)
    statuses = {p["global_player_id"]: p for p in report["players"]}
    confirmed = set(statuses)
    rows = player_rows(read_json(args.metrics_dir / "player_metrics.json"))
    roles = entity_roles(rows, confirmed)

    print("reading timelines ...", flush=True)
    timeline = read_json(args.run_dir / "field_map_timeline_polished.json")
    tracks, n_samples = sample_tracks(timeline, roles)
    ball = sample_ball(read_json(args.run_dir / "ball_timeline.json"), n_samples)
    boxes = boxes_by_frame(read_json(args.run_dir / "global_tracks_timeline.json"))

    claim_aligned, claim_camera = choose_claim_frame(boxes, confirmed)
    moments = {gid: choose_moments(boxes, gid) for gid in sorted(confirmed)}

    identity = identity_of(args.run_dir)
    duration_s = float(report["match"]["analyzed_duration_s"])
    tag_slots: dict[int, list] = {}
    if not args.no_tag_moments:
        tag_frames = {
            side: frames_from_detections(read_json(args.run_dir / f"detections_{side}_tracks.json"))
            for side in ("left", "right")
        }
        tag_slots = {
            gid: select_tag_moments(tag_frames, gid, duration_s=duration_s, frame_size=(FRAME_W, FRAME_H))
            for gid in sorted(confirmed)
        }
        del tag_frames

    wanted: dict[str, set[int]] = {"left": set(), "right": set()}
    claim_dets = boxes[claim_aligned][claim_camera]
    wanted[claim_camera].add(claim_dets[0]["frame_index"])
    for gid_moments in moments.values():
        for moment in gid_moments:
            wanted[moment["camera"]].add(moment["frame_index"])
    for slots in tag_slots.values():
        for slot in slots:
            for moment in slot["moments"]:
                wanted[moment["camera"]].add(moment["frame_index"])
    print(f"decoding {sum(len(v) for v in wanted.values())} frames ...", flush=True)
    images = {
        "left": read_frames(args.left_video, wanted["left"]),
        "right": read_frames(args.right_video, wanted["right"]),
    }

    out = args.out
    (out / "moments").mkdir(parents=True, exist_ok=True)

    # Claim frame: crop the sky away, keep the pitch, cap the width.
    claim_image = images[claim_camera][claim_dets[0]["frame_index"]]
    top = int(max(0, min(d["bbox"][1] for d in claim_dets) - 150))
    cropped = claim_image[top:]
    scale = min(1.0, CLAIM_MAX_WIDTH / cropped.shape[1])
    cropped = cv2.resize(cropped, (int(cropped.shape[1] * scale), int(cropped.shape[0] * scale)), cv2.INTER_AREA)
    cv2.imwrite(str(out / "claim.jpg"), cropped, [cv2.IMWRITE_JPEG_QUALITY, 84])

    kit_votes: dict[int, list[str | None]] = defaultdict(list)
    for det in claim_dets:
        if roles.get(det["gid"], {}).get("team"):
            kit_votes[det["gid"]].append(kit_colour(claim_image, det["bbox"]))

    moment_index: dict[str, list[dict[str, Any]]] = {}
    for gid, gid_moments in moments.items():
        entries = []
        for i, moment in enumerate(gid_moments):
            image = images[moment["camera"]][moment["frame_index"]]
            kit_votes[gid].append(kit_colour(image, moment["bbox"]))
            name = f"p{gid}_{i}.jpg"
            cv2.imwrite(str(out / "moments" / name), portrait_crop(image, moment["bbox"]), [cv2.IMWRITE_JPEG_QUALITY, 86])
            entries.append({"src": f"moments/{name}", "t": round(moment["aligned"] / 30.0, 1)})
        moment_index[f"p{gid}"] = entries

    team_of = {gid: info["team"] for gid, info in roles.items() if info["team"]}
    teams, flagged = kit_review(kit_votes, team_of)
    for gid in flagged:
        roles[gid] = {**roles[gid], "role": "player_review", "team": None}
        print(f"  kit check: G{gid} wears a different kit from its team label; held for review")

    people = []
    for det in claim_dets:
        info = roles.get(det["gid"])
        if info is None:
            continue
        x0, y0, x1, y1 = det["bbox"]
        people.append(
            {
                "key": f"p{det['gid']}",
                "role": info["role"],
                "team": info["team"],
                "box": [
                    round(x0 * scale, 1),
                    round((y0 - top) * scale, 1),
                    round(x1 * scale, 1),
                    round((y1 - top) * scale, 1),
                ],
            }
        )

    match = report["match"]
    players = []
    for gid in sorted(confirmed - flagged):
        summary = statuses[gid]
        players.append(
            {
                "key": f"p{gid}",
                "team": summary["team_id"],
                "coverage": {
                    "observed_s": summary["coverage"]["observed_time_s"],
                    "pct": summary["coverage"]["coverage_pct"],
                    "camera_support": summary["coverage"]["camera_support"],
                },
                "metrics": public_metrics(summary["metrics"]),
                "moments": moment_index.get(f"p{gid}", []),
            }
        )

    tag_count = 0
    if tag_slots:
        claimable = {player["key"] for player in players}
        tag_count = write_tag_moments(out, args.match_id, identity["run"], duration_s, tag_slots, images, claimable)

    entities = [
        {"key": f"p{gid}", "role": roles[gid]["role"], "team": roles[gid]["team"], "track": track}
        for gid, track in sorted(tracks.items())
    ]

    bundle = {
        "schema": BUNDLE_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "run": args.run_dir.name,
            "metrics": args.metrics_dir.name,
            "report_schema": report["schema_version"],
            "gate_policy": report["gate_policy_version"],
            "preview_assumptions": assumptions,
        },
        "match": {
            "id": args.match_id,
            "title": args.title,
            "venue": "ProKick",
            "occasion": "ProKick tournament",
            "month": "January 2026",
            "format": "Small-sided",
            "duration_s": match["analyzed_duration_s"],
            "is_partial": True,
            "sample_hz": 30 / SAMPLE_STEP,
            "field": {
                "length_m": match["field"]["length_m"],
                "width_m": match["field"]["width_m"],
                **FIELD_MARKINGS,
            },
            "orientation": "as seen from the touchline cameras; y grows toward the camera side",
        },
        "trust": {
            "overall": report["data_quality"]["status"],
            "eligibility": {
                key: {"status": value["status"], "explanation": value["explanation"]}
                for key, value in report["metric_eligibility"].items()
            },
            "ball_coverage_pct": round(100 * sum(1 for b in ball if b) / n_samples, 1),
            "visibility": report["report_scope"]["visibility"],
            "coverage_gates_pct": report["coverage_policy"]["gates_pct"],
            "players_held_for_review": len(flagged),
        },
        "teams": teams,
        "players": players,
        "identity": {**identity, "tag_moments": "tag_moments.json" if tag_slots else None},
        "claim": {
            "image": "claim.jpg",
            "camera": "CAM 0" if claim_camera == "left" else "CAM 1",
            "t": round(claim_aligned / 30.0, 1),
            "width": cropped.shape[1],
            "height": cropped.shape[0],
            "people": people,
        },
    }
    tracks_doc = {"sample_hz": 30 / SAMPLE_STEP, "unit": "dm", "entities": entities, "ball": ball}

    (out / "match.json").write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
    (out / "tracks.json").write_text(json.dumps(tracks_doc, separators=(",", ":")) + "\n", encoding="utf-8")

    statuses_seen = sorted({m["status"] for p in players for m in p["metrics"].values()})
    print(f"claim frame {claim_aligned} ({claim_camera}), {len(people)} people, statuses {statuses_seen}")
    print(f"teams {bundle['teams']}")
    print(f"tag moments {tag_count}, players named by their tags {len(identity['tagged'])}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
