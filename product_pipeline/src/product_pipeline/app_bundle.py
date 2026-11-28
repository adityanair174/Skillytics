"""The player app's match bundle (player-app/), built from a run's outputs.

Everything the app shows of a match comes from the run's own artifacts:

* positions  -- ``field_map_timeline_polished.json`` (trusted, fused, metres)
* metrics    -- ``player_metrics.json``
* statuses   -- the run's ``post_game_report.json``: the pipeline's own gate engine, never app-side
                guesses. A withheld metric arrives withheld with its value null, and the app never
                upgrades one
* imagery    -- frames and crops cut from the run's own input videos
* tag moments -- ``player_tags.select_tag_moments``: a few camera crops per player, spread over the
                match, where a player taps themselves after "Yes, that's me" (the taps become
                identity seeds)
* replay     -- ``replay.json``: where each claimable player is in each camera's footage, for the
                Living Replay. The footage itself is the slices' (gpu/app_replay.py), or
                player-app/scripts/export_replay.py's on the Mac

Two callers: the cloud finish (app_publish.py: from the finish's outputs and whole videos, then into
the app's store) and the Mac exports for Game 4 and Game 2 (player-app/scripts/). Only the Mac exports
offer the one preview assumption, ``assume_calibration_validated``, and it is always recorded in the
bundle; the cloud never assumes anything.

The run's big timelines (1-2 GB each for 24 minutes) are read one frame at a time (iter_array_items),
so a whole timeline is never held in memory.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

from .player_tags import TAG_MOMENTS_SCHEMA, frames_from_detections, select_tag_moments
from .post_game_report import build_post_game_report

BUNDLE_SCHEMA = "skillytics_player_app_bundle/0.1.0"
REPLAY_SCHEMA = "skillytics_player_app_replay/0.1.0"
BUNDLE_HZ = 10  # 30 fps -> every third frame
MIN_CLAIM_BBOX_H = 55.0
MOMENTS_PER_PLAYER = 3
MOMENT_SIZE = (200, 250)  # width, height of each portrait crop
CLAIM_MAX_WIDTH = 1600
TAG_CROP_MAX_WIDTH = 720
GOAL_WIDTH_M = 3.5
CAMERAS = ("left", "right")
# The app plays each camera's footage on the match clock. The footage is the camera's own frames, so a
# camera that starts a frame or two after the other is drawn that much early: invisible at 30 fps. More
# than this and the boxes would sit off the players, so the replay is left out instead.
MAX_REPLAY_OFFSET_FRAMES = 2

Log = Callable[[str], None]


@dataclass(frozen=True)
class MatchInfo:
    """What the bundle says about the match beyond what the run measured."""

    match_id: str
    title: str
    venue: str
    occasion: str
    month: str
    format: str = "Small-sided"
    is_partial: bool = False
    goal_width_m: float = GOAL_WIDTH_M


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ---- reading big JSON files one item at a time ----------------------------------------------------
_DECODER = json.JSONDecoder()
_WHITESPACE = " \t\n\r"


class _JsonStream:
    """Just enough of a streaming JSON reader for the run's timelines: whole values via the standard
    decoder, read from a buffer that grows a chunk at a time while a value is incomplete."""

    def __init__(self, handle: Any, chunk: int) -> None:
        self.handle = handle
        self.chunk = chunk
        self.buf = ""
        self.pos = 0
        self.eof = False

    def _more(self) -> bool:
        data = self.handle.read(self.chunk)
        if not data:
            self.eof = True
            return False
        self.buf = self.buf[self.pos :] + data
        self.pos = 0
        return True

    def peek(self) -> str:
        while True:
            while self.pos < len(self.buf) and self.buf[self.pos] in _WHITESPACE:
                self.pos += 1
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self._more():
                raise ValueError("the JSON ends early")

    def expect(self, char: str) -> None:
        found = self.peek()
        if found != char:
            raise ValueError(f"expected {char!r} in the JSON, found {found!r}")
        self.pos += 1

    def value(self) -> Any:
        self.peek()
        while True:
            try:
                value, end = _DECODER.raw_decode(self.buf, self.pos)
            except json.JSONDecodeError:
                if not self._more():
                    raise
                continue
            # A number at the end of the buffer may go on in the next chunk.
            if end == len(self.buf) and not self.eof and self._more():
                continue
            self.pos = end
            return value


def iter_array_items(
    path: Path, key: Optional[str] = None, head: Optional[Dict[str, Any]] = None, chunk: int = 1 << 20
) -> Iterator[Any]:
    """The items of a JSON file's top-level array (``key`` None), or of the array under ``key`` in its
    top-level object, one at a time. Top-level values before that array are put in ``head``; nothing
    after it is read."""
    with Path(path).open("r", encoding="utf-8") as handle:
        stream = _JsonStream(handle, chunk)
        if key is not None:
            stream.expect("{")
            while True:
                if stream.peek() == "}":
                    raise KeyError(f"{path}: no {key!r} array")
                name = stream.value()
                stream.expect(":")
                if name == key:
                    break
                value = stream.value()
                if head is not None:
                    head[name] = value
                if stream.peek() == ",":
                    stream.pos += 1
        stream.expect("[")
        if stream.peek() == "]":
            return
        while True:
            yield stream.value()
            if stream.peek() == ",":
                stream.pos += 1
                continue
            stream.expect("]")
            return


# ---- statuses -------------------------------------------------------------------------------------
def player_rows(player_metrics: Any) -> List[Dict[str, Any]]:
    if isinstance(player_metrics, list):
        return player_metrics
    return list(player_metrics.get("players") or [])


def load_report(metrics_dir: Path, assume_calibration_validated: bool) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """The run's statuses: its own ``post_game_report.json`` when it has one. Only the preview
    assumption (or a run without a report) rebuilds the report from the run's files."""
    own = metrics_dir / "post_game_report.json"
    if not assume_calibration_validated and own.is_file():
        return read_json(own), []
    run_manifest = read_json(metrics_dir / "run_manifest.json")
    assumptions: List[Dict[str, str]] = []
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


def possession_payload(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Team possession as the run's report shows it: who had more of the ball (``team_a``, ``team_b`` or ``even``)
    and, only when the report carries them, each team's share. None for a report without the block (before 0.6.0)
    or with possession withheld."""
    block = report.get("team_possession") or {}
    if block.get("status") in (None, "withheld"):
        return None
    teams = block.get("teams") or {}
    edge = block.get("edge") or {}
    return {
        "status": block["status"],
        "call": edge.get("call"),
        "share": {team: value["possession_pct"] for team, value in teams.items()} if teams else None,
        # the same call, 5 minutes at a time (post_game_report 0.8.0); none where the ball was barely held
        "segments": [{k: seg.get(k) for k in ("start_s", "end_s", "call")} for seg in edge.get("segments") or []],
    }


def team_ball_payload(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Each team's touches, passes and tackles as the run's report shows them (``team_ball_stats``, post_game_report
    0.9.0): only the stats the report shows, with its own status, reason codes and exact counts (the app rounds and
    words them, never upgrading the status). None for a report without the block or with every stat withheld."""
    block = report.get("team_ball_stats") or {}
    shown: Dict[str, Any] = {}
    for stat in ("touches", "passing", "tackles"):
        entry = block.get(stat) or {}
        teams = entry.get("teams")
        if entry.get("status") in (None, "withheld") or not teams:
            continue
        shown[stat] = {
            "status": entry["status"],
            "reason_codes": list(entry.get("reason_codes") or []),
            "teams": {team: int(count) for team, count in teams.items()},
        }
    return shown or None


def entity_roles(rows: List[Dict[str, Any]], confirmed: Set[int]) -> Dict[int, Dict[str, Any]]:
    """Map every global id to the role the app may show. Ids never reach the UI."""
    roles: Dict[int, Dict[str, Any]] = {}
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


# ---- positions ------------------------------------------------------------------------------------
def sample_tracks(
    frames: Iterable[Dict[str, Any]], roles: Dict[int, Dict[str, Any]], step: int
) -> Tuple[Dict[int, list], int]:
    """Every `step`-th frame of the field map: gid -> [x, y] in decimetres per sample (None unseen)."""
    points: Dict[int, Dict[int, list]] = defaultdict(dict)
    count = 0
    for frame_index, frame in enumerate(frames):
        count += 1
        if frame_index % step:
            continue
        sample_index = frame_index // step
        for entry in frame["players"]:
            gid = int(entry["global_player_id"])
            if gid not in roles:
                continue
            # Decimetres keep the bundle small; the app treats every position as an estimate anyway.
            points[gid][sample_index] = [round(entry["x_m"] * 10), round(entry["y_m"] * 10)]
    n_samples = (count + step - 1) // step
    return {gid: [by_sample.get(i) for i in range(n_samples)] for gid, by_sample in points.items()}, n_samples


def sample_ball(ball_timeline: List[Dict[str, Any]], n_samples: int, step: int) -> list:
    samples: list = [None] * n_samples
    for sample_index, frame_index in enumerate(range(0, len(ball_timeline), step)):
        if sample_index >= n_samples:
            break
        entry = ball_timeline[frame_index]
        if not entry.get("ball_detected") or not entry.get("ball_xy_m"):
            continue
        x_m, y_m = entry["ball_xy_m"]
        measured = 1 if entry.get("source") == "detection" else 0
        samples[sample_index] = [round(x_m * 10), round(y_m * 10), measured]
    return samples


# ---- frames and crops -----------------------------------------------------------------------------
def iou(a: List[float], b: List[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def boxes_by_frame(frames: Iterable[Dict[str, Any]]) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
    """aligned frame -> camera -> on-field detections carrying a global id."""
    out: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for frame in frames:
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


def isolation(box: Dict[str, Any], others: List[Dict[str, Any]]) -> float:
    return max((iou(box["bbox"], other["bbox"]) for other in others if other is not box), default=0.0)


def choose_claim_frame(boxes: Dict, selectable: Set[int]) -> Tuple[int, str]:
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


def choose_moments(boxes: Dict, gid: int, frame_size: Tuple[int, int]) -> List[Dict[str, Any]]:
    width, height = frame_size
    candidates = []
    for aligned, cameras in boxes.items():
        for camera, dets in cameras.items():
            for det in dets:
                box_h = det["bbox"][3] - det["bbox"][1]
                x0, y0, x1, y1 = det["bbox"]
                # Portraits need the whole player: skip boxes touching the frame edge.
                inside = x0 > 24 and x1 < width - 24 and y0 > 12 and y1 < height - 12
                if det["gid"] == gid and box_h >= 60 and inside and isolation(det, dets) < 0.05:
                    candidates.append((aligned, camera, det, box_h))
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


def video_size(video: Path) -> Tuple[int, int]:
    capture = cv2.VideoCapture(str(video))
    try:
        size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if min(size) <= 0:
        raise RuntimeError(f"{video}: could not read the frame size")
    return size


def read_frames(video: Path, wanted: Set[int]) -> Dict[int, np.ndarray]:
    """The wanted frames (counted from 0 in decode order), reading the video once from the start.
    Frames in between are only grabbed, not converted: about four times faster than reading them."""
    capture = cv2.VideoCapture(str(video))
    frames: Dict[int, np.ndarray] = {}
    index = 0
    last = max(wanted) if wanted else -1
    while index <= last:
        if not capture.grab():
            break
        if index in wanted:
            ok, image = capture.retrieve()
            if ok:
                frames[index] = image
        index += 1
    capture.release()
    missing = wanted - frames.keys()
    if missing:
        raise RuntimeError(f"{video.name}: could not decode frames {sorted(missing)[:5]}")
    return frames


def portrait_crop(image: np.ndarray, bbox: List[float]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    crop_h = max((y1 - y0) * 1.7, 120.0)
    crop_w = crop_h * MOMENT_SIZE[0] / MOMENT_SIZE[1]
    h, w = image.shape[:2]
    left = int(np.clip(cx - crop_w / 2, 0, w - crop_w))
    top = int(np.clip(cy - crop_h / 2, 0, h - crop_h))
    patch = image[top : top + int(crop_h), left : left + int(crop_w)]
    return cv2.resize(patch, MOMENT_SIZE, interpolation=cv2.INTER_AREA)


def kit_colour(image: np.ndarray, bbox: List[float]) -> Optional[str]:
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


def majority(votes: List[Optional[str]]) -> Tuple[Optional[str], float]:
    clear = [v for v in votes if v]
    if not clear:
        return None, 0.0
    colour = max(set(clear), key=clear.count)
    return colour, clear.count(colour) / len(clear)


def kit_review(
    player_votes: Dict[int, List[Optional[str]]], team_of: Dict[int, str]
) -> Tuple[Dict[str, Dict[str, Any]], Set[int]]:
    """Name each team by its kit and flag players whose own kit contradicts their team label.

    A flagged player keeps their metrics in the pipeline, but the app will not let anyone
    claim them or colour them by team until a person checks the label.
    """
    flagged: Set[int] = set()
    team_kit: Dict[str, Optional[str]] = {}
    for team in ("team_a", "team_b"):
        votes = [v for gid, vs in player_votes.items() if team_of.get(gid) == team for v in vs]
        team_kit[team], _ = majority(votes)
    for gid, votes in player_votes.items():
        colour, share = majority(votes)
        expected = team_kit.get(team_of.get(gid, ""))
        if colour and expected and colour != expected and share >= 0.6 and sum(1 for v in votes if v) >= 2:
            flagged.add(gid)
    names: Dict[str, Dict[str, Any]] = {}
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


def identity_of(run_dir: Path, run_name: Optional[str] = None) -> Dict[str, Any]:
    """Which identities this bundle's keys are: `run` changes whenever the run does (a claim made on
    another run's keys must be made again), and `tagged` maps each player named by their own tags
    (`run_game --identity-seeds`, player ids from the app's tag store) to their key."""
    manifest = read_json(run_dir / "run_manifest.json")
    seeds = (manifest.get("identity") or {}).get("identity_seeds") or {}
    return {
        "run": f"{run_name or run_dir.name}@{manifest.get('created_at_utc', '')}",
        "tagged": {player: f"p{gid}" for player, gid in sorted((seeds.get("player_global_ids") or {}).items())},
    }


def write_tag_moments(
    out: Path,
    match_id: str,
    run: str,
    duration_s: float,
    slots_by_gid: Dict[int, list],
    images: Dict,
    keys: Set[str],
    frame_size: Tuple[int, int],
) -> int:
    """`tag_moments.json` and one crop per moment under `tags/`, for the players the app can claim."""
    (out / "tags").mkdir(parents=True, exist_ok=True)
    players: Dict[str, list] = {}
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
        "frame": list(frame_size),
        "players": players,
    }
    (out / "tag_moments.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    return sum(len(slot["moments"]) for slots in players.values() for slot in slots)


def public_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only what a player-facing client needs; withheld values are already null."""
    keep = ("status", "value", "unit", "user_message", "reason_codes")
    out: Dict[str, Any] = {}
    for key, payload in metrics.items():
        entry = {k: payload[k] for k in keep if k in payload}
        if key == "speed_zones":
            entry.update({k: payload.get(k) for k in ("walk_m", "jog_m", "run_m", "sprint_m")})
        if key in ("accel_efforts", "decel_efforts"):
            entry["observed_time_s"] = payload.get("observed_time_s")
        if key == "passing":
            entry.update({k: payload.get(k) for k in ("attempts", "completed", "accuracy_pct")})
        if key == "tackles":
            entry.update({k: payload.get(k) for k in ("won", "lost")})
        out[key] = entry
    return out


# ---- the bundle -----------------------------------------------------------------------------------
def build_bundle(
    *,
    run_dir: Path,
    videos: Dict[str, Path],
    out: Path,
    info: MatchInfo,
    metrics_dir: Optional[Path] = None,
    assume_calibration_validated: bool = False,
    tag_moments: bool = True,
    run_name: Optional[str] = None,
    log: Log = print,
) -> Dict[str, Any]:
    """Write `match.json`, `tracks.json`, the claim frame, portrait moments and the tag moments into
    `out`, and return the bundle (match.json's content). `metrics_dir` defaults to `run_dir`."""
    run_dir = Path(run_dir)
    metrics_dir = Path(metrics_dir) if metrics_dir else run_dir
    report, assumptions = load_report(metrics_dir, assume_calibration_validated)
    statuses = {p["global_player_id"]: p for p in report["players"]}
    confirmed = set(statuses)
    rows = player_rows(read_json(metrics_dir / "player_metrics.json"))
    roles = entity_roles(rows, confirmed)

    fps = float(read_json(run_dir / "run_manifest.json").get("fps") or 30.0)
    step = max(1, round(fps / BUNDLE_HZ))
    sample_hz = fps / step
    frame_size = video_size(videos["left"])

    log("reading timelines ...")
    tracks, n_samples = sample_tracks(
        iter_array_items(run_dir / "field_map_timeline_polished.json", "frames"), roles, step
    )
    ball = sample_ball(read_json(run_dir / "ball_timeline.json"), n_samples, step)
    boxes = boxes_by_frame(iter_array_items(run_dir / "global_tracks_timeline.json", "frames"))

    claim_aligned, claim_camera = choose_claim_frame(boxes, confirmed)
    moments = {gid: choose_moments(boxes, gid, frame_size) for gid in sorted(confirmed)}

    identity = identity_of(run_dir, run_name)
    duration_s = float(report["match"]["analyzed_duration_s"])
    tag_slots: Dict[int, list] = {}
    if tag_moments:
        tag_frames = {}
        for side in CAMERAS:
            head: Dict[str, Any] = {}
            frames = iter_array_items(run_dir / f"detections_{side}_tracks.json", "frames", head)
            # frames_from_detections reads video_meta before the frames; the file has it first.
            first = next(frames, None)
            payload = {"video_meta": head.get("video_meta"), "frames": _chain(first, frames)}
            tag_frames[side] = frames_from_detections(payload)
        tag_slots = {
            gid: select_tag_moments(tag_frames, gid, duration_s=duration_s, frame_size=frame_size)
            for gid in sorted(confirmed)
        }
        del tag_frames

    wanted: Dict[str, Set[int]] = {side: set() for side in CAMERAS}
    claim_dets = boxes[claim_aligned][claim_camera]
    wanted[claim_camera].add(claim_dets[0]["frame_index"])
    for gid_moments in moments.values():
        for moment in gid_moments:
            wanted[moment["camera"]].add(moment["frame_index"])
    for slots in tag_slots.values():
        for slot in slots:
            for moment in slot["moments"]:
                wanted[moment["camera"]].add(moment["frame_index"])
    log(f"decoding {sum(len(v) for v in wanted.values())} frames ...")
    with ThreadPoolExecutor(max_workers=len(CAMERAS)) as pool:
        decoded = {side: pool.submit(read_frames, Path(videos[side]), wanted[side]) for side in CAMERAS}
        images = {side: future.result() for side, future in decoded.items()}
    del boxes

    out = Path(out)
    (out / "moments").mkdir(parents=True, exist_ok=True)

    # Claim frame: crop the sky away, keep the pitch, cap the width.
    claim_image = images[claim_camera][claim_dets[0]["frame_index"]]
    top = int(max(0, min(d["bbox"][1] for d in claim_dets) - 150))
    cropped = claim_image[top:]
    scale = min(1.0, CLAIM_MAX_WIDTH / cropped.shape[1])
    cropped = cv2.resize(cropped, (int(cropped.shape[1] * scale), int(cropped.shape[0] * scale)), cv2.INTER_AREA)
    cv2.imwrite(str(out / "claim.jpg"), cropped, [cv2.IMWRITE_JPEG_QUALITY, 84])

    kit_votes: Dict[int, List[Optional[str]]] = defaultdict(list)
    for det in claim_dets:
        if roles.get(det["gid"], {}).get("team"):
            kit_votes[det["gid"]].append(kit_colour(claim_image, det["bbox"]))

    moment_index: Dict[str, List[Dict[str, Any]]] = {}
    for gid, gid_moments in moments.items():
        entries = []
        for i, moment in enumerate(gid_moments):
            image = images[moment["camera"]][moment["frame_index"]]
            kit_votes[gid].append(kit_colour(image, moment["bbox"]))
            name = f"p{gid}_{i}.jpg"
            cv2.imwrite(
                str(out / "moments" / name), portrait_crop(image, moment["bbox"]), [cv2.IMWRITE_JPEG_QUALITY, 86]
            )
            entries.append({"src": f"moments/{name}", "t": round(moment["aligned"] / fps, 1)})
        moment_index[f"p{gid}"] = entries

    team_of = {gid: r["team"] for gid, r in roles.items() if r["team"]}
    teams, flagged = kit_review(kit_votes, team_of)
    for gid in flagged:
        roles[gid] = {**roles[gid], "role": "player_review", "team": None}
        log(f"  kit check: G{gid} wears a different kit from its team label; held for review")

    people = []
    for det in claim_dets:
        role = roles.get(det["gid"])
        if role is None:
            continue
        x0, y0, x1, y1 = det["bbox"]
        people.append(
            {
                "key": f"p{det['gid']}",
                "role": role["role"],
                "team": role["team"],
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
        tag_count = write_tag_moments(
            out, info.match_id, identity["run"], duration_s, tag_slots, images, claimable, frame_size
        )

    entities = [
        {"key": f"p{gid}", "role": roles[gid]["role"], "team": roles[gid]["team"], "track": track}
        for gid, track in sorted(tracks.items())
    ]

    length_m, width_m = match["field"]["length_m"], match["field"]["width_m"]
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "run": run_name or run_dir.name,
            "metrics": metrics_dir.name if metrics_dir != run_dir else (run_name or run_dir.name),
            "report_schema": report["schema_version"],
            "gate_policy": report["gate_policy_version"],
            "preview_assumptions": assumptions,
        },
        "match": {
            "id": info.match_id,
            "title": info.title,
            "venue": info.venue,
            "occasion": info.occasion,
            "month": info.month,
            "format": info.format,
            "duration_s": match["analyzed_duration_s"],
            "is_partial": info.is_partial,
            "sample_hz": sample_hz,
            "field": {
                "length_m": length_m,
                "width_m": width_m,
                "halfway_x_m": length_m / 2,
                "goal_width_m": info.goal_width_m,
                "goal_centre_y_m": width_m / 2,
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
        "possession": possession_payload(report),
        "team_ball": team_ball_payload(report),
        "players": players,
        "identity": {**identity, "tag_moments": "tag_moments.json" if tag_slots else None},
        "claim": {
            "image": "claim.jpg",
            "camera": "CAM 0" if claim_camera == "left" else "CAM 1",
            "t": round(claim_aligned / fps, 1),
            "width": cropped.shape[1],
            "height": cropped.shape[0],
            "people": people,
        },
    }
    tracks_doc = {"sample_hz": sample_hz, "unit": "dm", "entities": entities, "ball": ball}

    (out / "match.json").write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
    (out / "tracks.json").write_text(json.dumps(tracks_doc, separators=(",", ":")) + "\n", encoding="utf-8")

    statuses_seen = sorted({m["status"] for p in players for m in p["metrics"].values()})
    log(f"claim frame {claim_aligned} ({claim_camera}), {len(people)} people, statuses {statuses_seen}")
    log(f"teams {bundle['teams']}")
    log(f"tag moments {tag_count}, players named by their tags {len(identity['tagged'])}")
    log(f"wrote {out}")
    return bundle


def _chain(first: Any, rest: Iterator[Any]) -> Iterator[Any]:
    if first is not None:
        yield first
    yield from rest


# ---- the Living Replay ----------------------------------------------------------------------------
class ReplayMisaligned(ValueError):
    """The run's camera frames don't line up with the match clock closely enough for the footage."""


def player_boxes(
    frames: Iterable[Dict[str, Any]], keys: Dict[int, str], n_samples: int, step: int
) -> Tuple[Dict[str, Dict[str, List[int]]], Dict[str, List[int]]]:
    """key -> camera -> flat [x0, y0, x1, y1] per sample, -1 where the camera has no box; and the
    lowest and highest offset of each camera (its frame index minus the match's). Beyond
    MAX_REPLAY_OFFSET_FRAMES either way, ReplayMisaligned."""
    out = {key: {camera: [-1] * (4 * n_samples) for camera in CAMERAS} for key in keys.values()}
    best: Dict[Tuple[str, str, int], float] = {}
    offsets: Dict[str, List[int]] = {}
    for frame in frames:
        aligned = int(frame["aligned_frame_index"])
        if aligned % step:
            continue
        sample = aligned // step
        if sample >= n_samples:
            continue
        for track in frame["tracks"]:
            gid = track.get("global_player_id")
            camera = track.get("camera_id")
            if gid is None or int(gid) not in keys or camera not in CAMERAS:
                continue
            offset = int(track["frame_index"]) - aligned
            if abs(offset) > MAX_REPLAY_OFFSET_FRAMES:
                raise ReplayMisaligned(
                    f"{camera} frame {track['frame_index']} at match frame {aligned}: the footage would drift"
                )
            seen = offsets.setdefault(camera, [offset, offset])
            seen[0], seen[1] = min(seen[0], offset), max(seen[1], offset)
            key = keys[int(gid)]
            score = float(track.get("score") or 0.0)
            slot = (key, camera, sample)
            if best.get(slot, -1.0) >= score:
                continue  # a duplicate box for the same player: keep the more confident one
            best[slot] = score
            x0, y0, x1, y1 = (int(round(v)) for v in track["bbox_xyxy"])
            out[key][camera][4 * sample : 4 * sample + 4] = [x0, y0, x1, y1]
    return out, offsets


def replay_doc(run_dir: Path, bundle: Dict[str, Any], frame_size: Tuple[int, int], fps: float = 30.0) -> Dict[str, Any]:
    """`replay.json` for a bundle: where each claimable player is in each camera's footage, at the
    bundle's rate, in the camera's pixels. The footage goes at `replay/<camera>.mp4` next to it."""
    hz = float(bundle["match"]["sample_hz"])
    step = max(1, round(fps / hz))
    if abs(fps / step - hz) > 1e-6:
        raise ValueError(f"bundle is sampled at {hz} Hz, which isn't every n-th frame of {fps} fps")
    n_samples = int(round(float(bundle["match"]["duration_s"]) * hz))
    keys = {int(p["key"][1:]): p["key"] for p in bundle["players"]}
    boxes, offsets = player_boxes(
        iter_array_items(Path(run_dir) / "global_tracks_timeline.json", "frames"), keys, n_samples, step
    )
    doc: Dict[str, Any] = {
        "schema": REPLAY_SCHEMA,
        "hz": hz,
        "frame": list(frame_size),
        "cameras": {
            camera: {"src": f"replay/{camera}.mp4", "label": f"{camera.capitalize()} camera"} for camera in CAMERAS
        },
        "players": boxes,
    }
    if any(low or high for low, high in offsets.values()):
        doc["frame_offsets"] = {camera: offsets.get(camera, [0, 0]) for camera in CAMERAS}
    return doc


def write_replay_doc(out: Path, doc: Dict[str, Any]) -> Path:
    path = Path(out) / "replay.json"
    path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return path
