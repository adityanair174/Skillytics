"""Pictures of the touch evidence: a timeline per labelled window, and contact sheets of the errors.

Reads a ``diagnose_ball_events`` result (one cause per missed touch, extra touch and wrong player) and the run it
was made from, and writes, per labelled window:

- ``<window>_timeline.png``: labelled touches against the run's touches. Labelled dead balls are shaded; extra touches
  are black ticks with a letter for their cause; missed labelled touches are red crosses; touches the dead-ball filter
  marked (kept for possession, not counted) are grey ticks below them; the bottom rows show when the ball was found and
  when a camera sat on a still object (such as a spare ball);
- ``<window>_<kind>_<cause>_<page>.jpg``: contact sheets, one row per event: three crops from the camera that saw the
  ball, 0.2 s before, at and after the moment, with the ball (yellow; red on a still object), the player the run
  credited (green) and the labelled player (cyan; the click as a cross);
- ``index.html`` listing them, and ``evidence.json``.

The contact sheets are for people: is an "extra" touch really not a touch (or a touch the labels missed)? Is a missed
touch a ball the cameras never saw?

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.ball_events_evidence \\
      --diagnosis diag.json --out-dir <out> [--timelines-only]
"""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .build_player_identity_label_pack import person_boxes_at
from .build_touch_label_pack import run_alignment

CROP_W, CROP_H = 360, 270
OFFSETS = (-6, 0, 6)  # frames: 0.2 s before, at, after
CAPTION_H = 26
TEAM_COLOURS_BGR = {"team_a": (40, 160, 255), "team_b": (255, 140, 40)}
CAUSE_LETTERS = {
    "dead_ball": "D",
    "duplicate:same_player": "S",
    "duplicate:opponent": "O",
    "duplicate:teammate": "T",
    "timing": "t",
    "ball_jump": "J",
    "other": "?",
}


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def clock(frame: int, fps: float) -> str:
    seconds = frame / fps
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def pick_events(events: Sequence[Mapping[str, Any]], limit: int) -> List[Mapping[str, Any]]:
    """At most ``limit`` events, spread evenly in time."""
    ordered = sorted(events, key=lambda e: e["frame"])
    if len(ordered) <= limit:
        return ordered
    step = len(ordered) / limit
    return [ordered[int(i * step)] for i in range(limit)]


def camera_ball(tracks: Mapping[str, Mapping[int, Mapping[str, Any]]], camera: str, frame: int) -> Optional[Dict]:
    """The camera's ball at an aligned frame: pixel and whether the post-filter called it a still object."""
    row = tracks.get(camera, {}).get(frame)
    if not row or row.get("center_px") is None:
        return None
    still = row.get("post_filter_rejection_reason") == "static_object"
    if not row.get("ball_detected") and not still:
        return None
    return {"xy": row["center_px"], "still": still}


def where_to_look(
    event: Mapping[str, Any],
    timeline: Mapping[int, Mapping[str, Any]],
    tracks: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> Optional[Tuple[str, Tuple[float, float]]]:
    """Camera and image point to centre the crops on: the click, else the fused ball's camera and pixel near the
    moment, else any camera's ball near it."""
    click = event.get("click")
    if click:
        return click["camera"], (float(click["x"]), float(click["y"]))
    frame = int(event["frame"])
    for d in sorted(range(-8, 9), key=abs):
        row = timeline.get(frame + d) or {}
        if row.get("ball_detected") and row.get("center_px") is not None:
            decision = row.get("fusion_decision")
            camera = {"left_only": "left", "right_only": "right"}.get(decision) or row.get("selected_camera_id")
            if camera in ("left", "right"):
                return camera, (float(row["center_px"][0]), float(row["center_px"][1]))
    for d in sorted(range(-8, 9), key=abs):
        for camera in ("left", "right"):
            ball = camera_ball(tracks, camera, frame + d)
            if ball:
                return camera, (float(ball["xy"][0]), float(ball["xy"][1]))
    return None


def crop_box(centre: Tuple[float, float], size: Tuple[int, int]) -> Tuple[int, int, int, int]:
    w, h = size
    x0 = int(round(min(max(centre[0] - CROP_W / 2, 0), w - CROP_W)))
    y0 = int(round(min(max(centre[1] - CROP_H / 2, 0), h - CROP_H)))
    return x0, y0, x0 + CROP_W, y0 + CROP_H


class FrameReader:
    def __init__(self, video: Path):
        self.cap = cv2.VideoCapture(str(video))
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.next_index = -1

    def read(self, index: int) -> Optional[np.ndarray]:
        if index < 0:
            return None
        if not (0 <= index - self.next_index < 45):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.next_index = index
        frame = None
        while self.next_index <= index:
            ok, frame = self.cap.read()
            if not ok:
                return None
            self.next_index += 1
        return frame


def draw_event_row(
    event: Mapping[str, Any],
    kind: str,
    readers: Mapping[str, FrameReader],
    starts: Mapping[str, int],
    timeline: Mapping[int, Mapping[str, Any]],
    tracks: Mapping[str, Mapping[int, Mapping[str, Any]]],
    boxes: Mapping[str, Mapping[int, List[Dict[str, Any]]]],
    fps: float,
) -> np.ndarray:
    row = np.full((CROP_H + CAPTION_H, CROP_W * len(OFFSETS), 3), 30, dtype=np.uint8)
    look = where_to_look(event, timeline, tracks)
    frame = int(event["frame"])
    credited = event.get("player") if kind != "missed" else None
    if kind == "wrong_player":
        credited = event.get("run_player")
    labelled = event.get("labelled")
    if look is None:
        cv2.putText(row, "ball not seen by either camera here", (12, CROP_H // 2), 0, 0.6, (200, 200, 200), 1)
    else:
        camera, centre = look
        reader = readers[camera]
        x0, y0, x1, y1 = crop_box(centre, reader.size)
        for k, offset in enumerate(OFFSETS):
            image = reader.read(frame + offset + starts[camera])
            if image is None:
                continue
            tile = image[y0:y1, x0:x1].copy()
            for box in boxes.get(camera, {}).get(frame + offset + starts[camera], []):
                gid = box.get("global_player_id")
                colour = (60, 220, 60) if gid == credited else (255, 255, 0) if gid == labelled else None
                if colour is None:
                    continue
                bx0, by0, bx1, by1 = (int(v) for v in box["bbox_xyxy"])
                cv2.rectangle(tile, (bx0 - x0, by0 - y0), (bx1 - x0, by1 - y0), colour, 2)
            ball = camera_ball(tracks, camera, frame + offset)
            if ball:
                bx, by = int(ball["xy"][0] - x0), int(ball["xy"][1] - y0)
                cv2.circle(tile, (bx, by), 9, (0, 0, 255) if ball["still"] else (0, 230, 255), 2)
            click = event.get("click")
            if click and offset == 0 and click["camera"] == camera:
                cx, cy = int(click["x"] - x0), int(click["y"] - y0)
                cv2.drawMarker(tile, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(tile, f"{offset / fps:+.1f}s", (6, 18), 0, 0.5, (255, 255, 255), 1)
            row[:CROP_H, k * CROP_W : (k + 1) * CROP_W] = tile
        cv2.putText(row, camera, (CROP_W * len(OFFSETS) - 60, 18), 0, 0.5, (255, 255, 255), 1)
    parts = [clock(frame, fps), event.get("cause", "")]
    if credited is not None:
        parts.append(f"run: id {credited} {event.get('team') or ''}".strip())
    if event.get("probability") is not None:
        parts.append(f"p={float(event['probability']):.2f}")
    if labelled is not None:
        parts.append(f"label: id {labelled}")
    if kind == "missed" and event.get("labelled_team"):
        parts.append(f"labelled team {event['labelled_team']}")
    cv2.putText(row, "  |  ".join(parts), (8, CROP_H + 18), 0, 0.5, (235, 235, 235), 1)
    return row


def timeline_png(window_id: str, diag: Mapping[str, Any], run: Mapping[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps = run["fps"]
    start, end = diag["window"]["start"], diag["window"]["end"]
    events = diag["events"]
    t = lambda f: (f - start) / fps  # noqa: E731
    fig, ax = plt.subplots(figsize=(18, 3.6))
    stops = events.get("stoppages", [])
    labels = sorted([m["label_frame"] for m in events["matched"]] + [m["frame"] for m in events["missed"]])
    for s in stops:
        nxt = [f for f in labels if f > s]
        ax.axvspan(t(s), t(nxt[0] if nxt else end), color="0.88", zorder=0)
    mapping = {}
    for m in events["matched"]:
        if m.get("team") in TEAM_COLOURS_BGR:
            mapping.setdefault(m["label_team"], []).append(m["team"])
    label_team = {k: max(set(v), key=v.count) for k, v in mapping.items()}

    def colour(team: Optional[str]) -> Tuple[float, float, float]:
        bgr = TEAM_COLOURS_BGR.get(team or "", (120, 120, 120))
        return (bgr[2] / 255, bgr[1] / 255, bgr[0] / 255)

    for m in events["matched"]:
        ax.vlines(t(m["label_frame"]), 2.6, 3.4, color=colour(label_team.get(m["label_team"])), lw=1.4)
        ax.vlines(t(m["frame"]), 1.6, 2.4, color=colour(m.get("team")), lw=1.4)
    for m in events["missed"]:
        ax.vlines(t(m["frame"]), 2.6, 3.4, color=colour(label_team.get(m["team"])), lw=1.4)
        ax.plot(t(m["frame"]), 3.55, "x", color="red", ms=5)
    for e in events["extra"]:
        ax.vlines(t(e["frame"]), 1.6, 2.4, color="black", lw=1.4)
        ax.text(t(e["frame"]), 1.45, CAUSE_LETTERS.get(e["cause"], "?"), fontsize=6, ha="center", va="top")
    marked = events.get("dead_ball_marked", [])  # dead_ball_filter: kept for possession, not counted
    for e in marked:
        ax.vlines(t(e["frame"]), 1.0, 1.25, color="0.55", lw=1.4)
    found = run["found"][start:end]
    still = run["still"][start:end]
    xs = np.arange(start, end)
    ax.fill_between(t(xs), 0.55, 0.95, where=found, color="0.45", step="mid", lw=0)
    ax.fill_between(t(xs), 0.1, 0.5, where=still, color="red", step="mid", lw=0)
    ax.set_yticks([0.3, 0.75, 1.12, 2.0, 3.0])
    ax.set_yticklabels(
        ["camera on a still object", "ball found", "marked dead ball", "run touches", "labelled touches"]
    )
    ax.set_ylim(0, 3.8)
    ax.set_xlim(0, (end - start) / fps)
    ticks = np.arange(0, (end - start) / fps + 1, 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([clock(int(start + x * fps), fps) for x in ticks])
    extras = defaultdict(int)
    for e in events["extra"]:
        extras[CAUSE_LETTERS.get(e["cause"], "?")] += 1
    legend = "  ".join(f"{k}={v}" for k, v in sorted(extras.items()))
    ax.set_title(
        f"{window_id}: labelled {len(events['matched']) + len(events['missed'])}, run "
        f"{len(events['matched']) + len(events['extra'])}, matched {len(events['matched'])}, missed (red x) "
        f"{len(events['missed'])}; extras {legend} (D dead ball, S/O/T duplicate by the same player/opponent/teammate, "
        f"t timing, J ball jump); grey = labelled dead ball; {len(marked)} more run touches marked dead ball "
        "(not counted)",
        fontsize=8,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def build_evidence(
    diagnosis: Mapping[str, Any], out_dir: Path, per_group: int = 12, sheets: bool = True
) -> Dict[str, Any]:
    run_dir = Path(diagnosis["run_dir"])
    manifest = _load(run_dir / "run_manifest.json")
    fps = float(manifest.get("fps") or 30.0)
    align = run_alignment(manifest)
    starts = {"left": align["left_start_frame"], "right": align["right_start_frame"]}
    n = align["aligned_frames"]
    timeline = {int(r["aligned_frame_index"]): r for r in _load(run_dir / "ball_timeline.json")}
    tracks: Dict[str, Dict[int, Dict[str, Any]]] = {}
    still = np.zeros(n, dtype=bool)
    for camera in ("left", "right"):
        payload = _load(run_dir / f"ball_tracks_{camera}.json")
        rows = {}
        for frame in payload.get("frames", []):
            aligned = int(frame["frame_index"]) - starts[camera]
            rows[aligned] = frame
            if frame.get("post_filter_rejection_reason") == "static_object" and 0 <= aligned < n:
                still[aligned] = True
        tracks[camera] = rows
    found = np.zeros(n, dtype=bool)
    for i, row in timeline.items():
        if 0 <= i < n and row.get("ball_detected"):
            found[i] = True
    groups: List[Tuple[str, str, str, List[Mapping[str, Any]]]] = []
    for window_id, diag in diagnosis["windows"].items() if sheets else ():
        for kind in ("extra", "missed", "wrong_player"):
            by_cause: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
            for event in diag["events"][kind]:
                by_cause[event["cause"]].append(event)
            for cause, events in sorted(by_cause.items(), key=lambda item: -len(item[1])):
                groups.append((window_id, kind, cause, pick_events(events, per_group)))
    wanted: Dict[str, set] = {"left": set(), "right": set()}
    for _, _, _, events in groups:
        for event in events:
            for camera in ("left", "right"):
                for offset in OFFSETS:
                    wanted[camera].add(int(event["frame"]) + offset + starts[camera])
    detections: Dict[str, Any] = {}
    readers: Dict[str, Any] = {}
    if groups:
        for camera, name in (("left", "detections_left_tracks.json"), ("right", "detections_right_tracks.json")):
            payload = _load(run_dir / name)
            detections[camera] = person_boxes_at(payload, sorted(wanted[camera]))
            del payload
        inputs = manifest["inputs"]
        readers = {camera: FrameReader(Path(inputs[f"{camera}_video"])) for camera in ("left", "right")}
    out_dir.mkdir(parents=True, exist_ok=True)
    index: Dict[str, Any] = {"run_dir": str(run_dir), "pack_dir": diagnosis.get("pack_dir"), "windows": {}}
    run = {"fps": fps, "found": found, "still": still}
    for window_id, diag in diagnosis["windows"].items():
        name = f"{Path(str(diagnosis.get('pack_dir', ''))).name}_{window_id}"
        timeline_png(name, diag, run, out_dir / f"{name}_timeline.png")
        index["windows"][name] = {"timeline": f"{name}_timeline.png", "sheets": []}
    for window_id, kind, cause, events in groups:
        name = f"{Path(str(diagnosis.get('pack_dir', ''))).name}_{window_id}"
        rows = [draw_event_row(e, kind, readers, starts, timeline, tracks, detections, fps) for e in events]
        if not rows:
            continue
        safe = cause.replace(":", "-")
        image = f"{name}_{kind}_{safe}.jpg"
        cv2.imwrite(str(out_dir / image), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        total = len(diagnosis["windows"][window_id]["events"][kind])
        index["windows"][name]["sheets"].append(
            {"kind": kind, "cause": cause, "image": image, "shown": len(rows), "of_kind": total}
        )
    (out_dir / "evidence.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    (out_dir / "index.html").write_text(index_html(index), encoding="utf-8")
    return index


def index_html(index: Mapping[str, Any]) -> str:
    parts = [
        "<!doctype html><meta charset=utf-8><title>Touch evidence</title>",
        "<style>body{font:14px system-ui;margin:16px;background:#111;color:#ddd}img{max-width:100%}"
        "h2{margin-top:32px}</style>",
        "<h1>Touch evidence</h1><p>Yellow circle: the ball in this camera (red: a still object). Green box: the player "
        "the run credited. Cyan: the labelled player (cross: the click).</p>",
    ]
    for name, window in index["windows"].items():
        parts.append(f"<h2>{html.escape(name)}</h2><img src='{window['timeline']}'>")
        for sheet in window["sheets"]:
            parts.append(
                f"<h3>{html.escape(sheet['kind'])}: {html.escape(sheet['cause'])} "
                f"({sheet['shown']} shown)</h3><img src='{sheet['image']}'>"
            )
    return "\n".join(parts) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Timeline and contact sheets of the touch evidence.")
    parser.add_argument("--diagnosis", type=Path, required=True, help="A diagnose_ball_events result.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=12, help="Events per (window, kind, cause) sheet.")
    parser.add_argument("--timelines-only", action="store_true", help="No contact sheets (no video is read).")
    args = parser.parse_args(argv)
    index = build_evidence(_load(args.diagnosis), args.out_dir, args.per_group, sheets=not args.timelines_only)
    sheets = sum(len(w["sheets"]) for w in index["windows"].values())
    print(f"wrote {len(index['windows'])} timelines and {sheets} sheets to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
