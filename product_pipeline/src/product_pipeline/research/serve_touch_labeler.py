"""Serve a local page for marking every touch in a touch labelling pack (see ``build_touch_label_pack``).

The page plays one window's side-by-side clip. While it plays, ``1`` / ``2`` mark a touch by team A / B at the
current frame and ``x`` a stoppage (ball out, foul, goal), which ends a passing move. Clicking on the player is
optional: it adds who touched the ball (camera and point) to the nearest unclicked touch of that team, or marks a
new touch.

A second mode, "who touched it", walks through the tapped touches one by one: it replays the second before each,
pauses on it, and takes one answer: a click on the player (on any frame within ``PICK_REACH_FRAMES`` of the touch,
kept as ``pick_frame``), ``s`` for the same player as the previous touch, or ``n`` when the person cannot tell.
Labels are saved to ``labels.json`` beside ``pack.json`` on every change: written atomically, the
previous version kept as ``labels.json.bak``, and a snapshot under ``labels_history/`` at most every ten minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

LABELS_SCHEMA = "touch_labels/1"
KINDS = ("touch", "stoppage")
TEAMS = ("A", "B")
SIDES = ("left", "right")
EVENT_ID = re.compile(r"^e\d{1,6}$")
SNAPSHOT_EVERY_S = 600
# A click on who touched the ball may be on a frame near the touch, where the player is easier to see.
PICK_REACH_FRAMES = 45


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def empty_labels() -> Dict[str, Any]:
    return {"schema": LABELS_SCHEMA, "events": [], "done_windows": [], "updated_at_utc": None}


def validate_labels(payload: Any, pack: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Labels must be an object")
    windows = {w["id"]: w for w in pack["windows"]}
    events_in = payload.get("events", [])
    if not isinstance(events_in, list):
        raise ValueError("events must be a list")
    events: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for event in events_in:
        if not isinstance(event, dict):
            raise ValueError("Each event must be an object")
        event_id = str(event.get("id", ""))
        if not EVENT_ID.match(event_id) or event_id in seen:
            raise ValueError(f"Bad or repeated event id: {event_id!r}")
        window = windows.get(str(event.get("window", "")))
        if window is None:
            raise ValueError(f"Event {event_id} names an unknown window")
        kind = str(event.get("kind", ""))
        if kind not in KINDS:
            raise ValueError(f"Event {event_id} kind must be touch or stoppage, not {kind!r}")
        frame = int(event.get("aligned_frame"))
        if not window["start_aligned"] <= frame < window["end_aligned"]:
            raise ValueError(f"Event {event_id} frame {frame} is outside window {window['id']}")
        clean: Dict[str, Any] = {"id": event_id, "window": window["id"], "kind": kind, "aligned_frame": frame}
        if kind == "touch":
            team = str(event.get("team", ""))
            if team not in TEAMS:
                raise ValueError(f"Touch {event_id} team must be A or B")
            clean["team"] = team
            # Tapped touches carry only the team. Who touched it is one answer at most: a click on the player
            # (camera and point), the same player as the previous touch, or "cannot tell".
            answers = [event.get("camera") is not None, bool(event.get("same_as_previous")), bool(event.get("unseen"))]
            if sum(answers) > 1:
                raise ValueError(f"Touch {event_id} has more than one answer to who touched it")
            if event.get("same_as_previous"):
                clean["same_as_previous"] = True
            elif event.get("unseen"):
                clean["unseen"] = True
            elif event.get("camera") is not None:
                camera = str(event["camera"])
                if camera not in SIDES:
                    raise ValueError(f"Touch {event_id} camera must be left or right")
                width, height = pack["source_size"][camera]
                if event.get("x") is None or event.get("y") is None:
                    raise ValueError(f"Touch {event_id} names a camera but no point")
                x, y = float(event["x"]), float(event["y"])
                if not (0 <= x <= width and 0 <= y <= height):
                    raise ValueError(f"Touch {event_id} point is outside the {camera} frame")
                clean.update({"camera": camera, "x": round(x, 1), "y": round(y, 1)})
                if event.get("pick_frame") is not None:
                    pick = int(event["pick_frame"])
                    if (
                        abs(pick - frame) > PICK_REACH_FRAMES
                        or not window["start_aligned"] <= pick < window["end_aligned"]
                    ):
                        raise ValueError(f"Touch {event_id} click frame {pick} is too far from the touch or the window")
                    if pick != frame:
                        clean["pick_frame"] = pick
        seen.add(event_id)
        events.append(clean)
    events.sort(key=lambda e: (e["window"], e["aligned_frame"], e["id"]))
    done = payload.get("done_windows", [])
    if not isinstance(done, list) or any(str(w) not in windows for w in done):
        raise ValueError("done_windows must list window ids")
    return {"schema": LABELS_SCHEMA, "events": events, "done_windows": sorted({str(w) for w in done})}


def has_pick(event: Dict[str, Any]) -> bool:
    """A touch whose player has been answered: clicked, the same as the previous touch, or cannot tell."""
    return event.get("camera") is not None or bool(event.get("same_as_previous")) or bool(event.get("unseen"))


def label_progress(labels: Dict[str, Any], pack: Dict[str, Any]) -> Dict[str, Any]:
    per_window = {w["id"]: {"touches": 0, "stoppages": 0, "picked": 0} for w in pack["windows"]}
    for event in labels.get("events", []):
        per_window[event["window"]]["touches" if event["kind"] == "touch" else "stoppages"] += 1
        per_window[event["window"]]["picked"] += int(event["kind"] == "touch" and has_pick(event))
    return {"per_window": per_window, "done_windows": labels.get("done_windows", [])}


class TouchLabelStore:
    def __init__(self, pack_dir: Path, labels_json: Optional[Path] = None) -> None:
        self.pack_dir = pack_dir.resolve()
        self.pack = _load_json(self.pack_dir / "pack.json")
        self.labels_json = labels_json or (self.pack_dir / "labels.json")
        if self.labels_json.exists():
            stored = _load_json(self.labels_json)
            self.labels = validate_labels(stored, self.pack) | {"updated_at_utc": stored.get("updated_at_utc")}
        else:
            self.labels = empty_labels()

    def state(self) -> Dict[str, Any]:
        return {
            "pack": self.pack,
            "labels": self.labels,
            "progress": label_progress(self.labels, self.pack),
            "pick_reach_frames": PICK_REACH_FRAMES,
        }

    def save(self, payload: Any) -> Dict[str, Any]:
        labels = validate_labels(payload, self.pack)
        labels["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self._write(labels)
        self.labels = labels
        return {"updated_at_utc": labels["updated_at_utc"], "progress": label_progress(labels, self.pack)}

    def _write(self, labels: Dict[str, Any]) -> None:
        path = self.labels_json
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(labels, indent=1), encoding="utf-8")
        if path.exists():
            shutil.copyfile(path, path.with_suffix(path.suffix + ".bak"))
        os.replace(tmp, path)
        history = path.parent / "labels_history"
        history.mkdir(exist_ok=True)
        snapshots = sorted(history.glob("labels_*.json"))
        if not snapshots or (datetime.now().timestamp() - snapshots[-1].stat().st_mtime) >= SNAPSHOT_EVERY_S:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            shutil.copyfile(path, history / f"labels_{stamp}.json")

    def clip_path(self, rel: str) -> Path:
        path = (self.pack_dir / rel).resolve()
        if self.pack_dir not in path.parents or path.suffix.lower() != ".mp4" or not path.is_file():
            raise FileNotFoundError(rel)
        return path


def parse_range(header: Optional[str], size: int) -> Optional[tuple[int, int]]:
    """``bytes=a-b`` / ``bytes=a-`` / ``bytes=-n`` -> inclusive (start, end); None for no or unusable range."""
    if not header or not header.startswith("bytes=") or "," in header:
        return None
    first, _, last = header[len("bytes=") :].partition("-")
    try:
        if first == "":
            n = int(last)
            start, end = max(0, size - n), size - 1
        else:
            start = int(first)
            end = min(int(last), size - 1) if last else size - 1
    except ValueError:
        return None
    if start > end or start >= size:
        return None
    return start, end


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Touch labeller</title>
<style>
  :root { --bg:#111418; --panel:#1b2027; --text:#e8ecf1; --muted:#93a0ae; --a:#ff5a5a; --b:#4ea3ff; --stop:#f2c14e; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.4 system-ui, sans-serif; }
  header { display:flex; gap:12px; align-items:center; padding:8px 12px; background:var(--panel); flex-wrap:wrap; }
  header button { background:#2a313b; color:var(--text); border:1px solid #3a434f; border-radius:6px; padding:4px 10px; cursor:pointer; }
  header button.on { background:#3d4a5c; border-color:#7d8da0; }
  #team { font-weight:700; padding:3px 10px; border-radius:6px; }
  #team.A { background:var(--a); color:#111; } #team.B { background:var(--b); color:#111; } #team.none { background:#444; }
  main { display:grid; grid-template-columns: 1fr 320px; gap:10px; padding:10px; }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; } aside { max-height: 40vh; } }
  #viewport { overflow:hidden; }
  #stage { position:relative; width:100%; }
  video { width:100%; display:block; background:#000; cursor:crosshair; }
  canvas { position:absolute; left:0; top:0; pointer-events:none; }
  #clock { font: 600 18px ui-monospace, monospace; }
  aside { background:var(--panel); border-radius:8px; padding:10px; max-height: calc(100vh - 80px); overflow:auto; }
  .ev { display:flex; gap:8px; padding:3px 6px; border-radius:4px; cursor:pointer; font-family:ui-monospace, monospace; }
  .ev:hover { background:#262d36; } .ev.sel { background:#3d4a5c; }
  .tA { color:var(--a); } .tB { color:var(--b); } .stop { color:var(--stop); }
  .help { color:var(--muted); font-size:12px; } .help b { color:var(--text); }
  #status { color:var(--muted); margin-left:auto; }
</style>
</head>
<body>
<header>
  <span id="windows"></span>
  <span id="clock">--:--.--</span>
  <span>last <span id="team" class="none">press 1 / 2</span></span>
  <span>mode <button id="modeTap" class="on">Tap touches</button><button id="modeWho">Who touched it</button></span>
  <span id="pickcount"></span>
  <span>speed <button data-rate="0.25">¼</button><button data-rate="0.5">½</button><button data-rate="1">1</button></span>
  <label><input type="checkbox" id="done"> window done</label>
  <span id="status"></span>
</header>
<main>
  <div>
    <div id="viewport"><div id="stage"><video id="video" preload="auto" playsinline></video><canvas id="overlay"></canvas></div></div>
    <div id="helpTap">
    <p class="help">
      Let it play (½ speed). Each time a player plays the ball, press <b>1</b> (team A) or <b>2</b> (team B).
      Press <b>x</b> when the ball goes dead (out, foul, goal). No need to pause.
      <b>Touch</b> = receives it, passes, shoots, tackles, intercepts, clears, heads, a deflection, or the keeper
      handles it. Every touch counts, the same player's next ones too (control, then pass: two presses).
    </p>
    <p class="help">
      <b>Space</b> play/pause, <b>←</b> / <b>→</b> back / forward one second (<b>Shift</b>: five), <b>,</b> /
      <b>.</b> one frame, <b>z</b> undo the last mark, <b>Delete</b> remove the selected mark (click it in the
      list). Optional: pause and click on the player to record who it was.
    </p>
    </div>
    <div id="helpWho" hidden>
    <p class="help">
      Each tapped touch replays from a second before and stops on it. <b>Click the player who touched the ball</b>
      (either camera; the frame you click on counts, so pause where they are clearest). <b>s</b> = the same player as
      the previous touch (control, then pass). <b>n</b> = cannot tell (hidden, or there was no touch).
      It moves on to the next unanswered touch by itself.
    </p>
    <p class="help">
      <b>r</b> replay, <b>←</b> / <b>→</b> previous / next touch, <b>Space</b> play/pause, <b>,</b> / <b>.</b> one
      frame, <b>z</b> zoom 3× where the mouse is (again to zoom out), <b>Backspace</b> clear this answer, <b>1</b> /
      <b>2</b> correct this touch's team.
      A dashed ring is the previous touch's player.
    </p>
    </div>
    <p class="help" id="teamnotes"></p>
  </div>
  <aside><div id="progress" class="help"></div><div id="events"></div></aside>
</main>
<script>
let pack, labels, win, nextId = 1, team = null, selected = null, frame = 0;
// Who-touched-it mode: the current touch, and the loop that replays the second before it.
let mode = "tap", cur = 0, loopStop = null, loopRest = 0, pickReach = 45, zoomed = false, mouse = null;
const LEAD = 36, TAIL = 9, ZOOM = 3;
const video = document.getElementById("video"), canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

function clock(aligned) {
  const s = aligned / pack.fps, m = Math.floor(s / 60), r = s - 60 * m;
  return String(m).padStart(2, "0") + ":" + r.toFixed(2).padStart(5, "0");
}
function currentFrame() { return Math.min(win.end_aligned - win.start_aligned - 1, Math.max(0, Math.floor(video.currentTime * pack.fps + 1e-3))); }
function seekFrame(f) {
  f = Math.min(win.end_aligned - win.start_aligned - 1, Math.max(0, f));
  video.currentTime = (f + 0.3) / pack.fps;
}
function winEvents() { return labels.events.filter(e => e.window === win.id).sort((a, b) => a.aligned_frame - b.aligned_frame); }
function winTouches() { return winEvents().filter(e => e.kind === "touch"); }
function hasPick(e) { return !!(e.camera || e.same_as_previous || e.unseen); }
function previousEvent(e) { const own = winEvents(), i = own.indexOf(e); return i > 0 ? own[i - 1] : null; }

async function load() {
  const state = await (await fetch("/api/state")).json();
  pack = state.pack; labels = state.labels; pickReach = state.pick_reach_frames || pickReach;
  for (const e of labels.events) nextId = Math.max(nextId, parseInt(e.id.slice(1)) + 1);
  const notes = Object.entries(pack.team_notes || {}).filter(([, v]) => v).map(([k, v]) => k + " = " + v);
  document.getElementById("teamnotes").textContent = notes.length ? "Teams: " + notes.join(" · ") : "";
  const box = document.getElementById("windows");
  for (const w of pack.windows) {
    const b = document.createElement("button");
    b.textContent = w.id + " " + w.label; b.onclick = () => openWindow(w); b.dataset.win = w.id; box.appendChild(b);
  }
  openWindow(pack.windows[0]);
}
function openWindow(w) {
  win = w; selected = null;
  document.querySelectorAll("#windows button").forEach(b => b.classList.toggle("on", b.dataset.win === w.id));
  video.src = "/clips/" + w.clip.split("/").pop();
  video.playbackRate = 0.5; video.defaultPlaybackRate = 0.5;
  document.getElementById("done").checked = labels.done_windows.includes(w.id);
  if (mode === "who") video.addEventListener("loadeddata", () => setMode("who"), { once: true });
  render();
}
function setMode(m) {
  mode = m; loopStop = null; video.pause();
  document.getElementById("modeTap").classList.toggle("on", m === "tap");
  document.getElementById("modeWho").classList.toggle("on", m === "who");
  document.getElementById("helpTap").hidden = m !== "tap";
  document.getElementById("helpWho").hidden = m !== "who";
  if (m === "who") { const i = winTouches().findIndex(e => !hasPick(e)); goTouch(i < 0 ? 0 : i); } else render();
}
function goTouch(i) {
  // Replay from LEAD frames before the touch to TAIL after it, then rest on the touch itself.
  const touches = winTouches(); if (!touches.length) { render(); return; }
  cur = Math.max(0, Math.min(touches.length - 1, i)); const e = touches[cur]; selected = e.id;
  if (zoomed) toggleZoom();
  video.pause(); video.playbackRate = 0.5;
  loopRest = e.aligned_frame - win.start_aligned; loopStop = loopRest + TAIL;
  seekFrame(loopRest - LEAD); video.play(); render();
}
function nextUnanswered() {
  const touches = winTouches();
  for (let k = 1; k <= touches.length; k++) {
    const i = (cur + k) % touches.length; if (!hasPick(touches[i])) { goTouch(i); return; }
  }
  video.pause(); loopStop = null; render();
  document.getElementById("status").textContent = "every touch in this window is answered";
}
function clearPick(e) { for (const k of ["camera", "x", "y", "pick_frame", "same_as_previous", "unseen"]) delete e[k]; }
function answer(e, fields) { clearPick(e); Object.assign(e, fields); render(); save(); setTimeout(nextUnanswered, 250); }
function setTeam(t) {
  team = t; const el = document.getElementById("team");
  el.className = t; el.textContent = t === "A" ? "A" : "B";
}
async function save() {
  const status = document.getElementById("status");
  status.textContent = "saving…";
  const res = await fetch("/api/labels", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(labels) });
  const out = await res.json();
  if (!res.ok) { status.textContent = "NOT SAVED: " + out.error; status.style.color = "#ff8080"; return; }
  status.style.color = ""; status.textContent = "saved " + new Date(out.updated_at_utc).toLocaleTimeString();
  showProgress(out.progress);
}
function showProgress(p) {
  if (!p) return;
  document.getElementById("progress").textContent = Object.entries(p.per_window)
    .map(([w, c]) => w + ": " + c.touches + " touches (" + c.picked + " answered), " + c.stoppages + " stoppages" + (p.done_windows.includes(w) ? " ✓" : "")).join(" · ");
}
function addEvent(e) {
  e.id = "e" + (nextId++); e.window = win.id; labels.events.push(e); selected = e.id; render(); save();
}
function removeEvent(id) {
  labels.events = labels.events.filter(e => e.id !== id); if (selected === id) selected = null; render(); save();
}
function panelGeometry() {
  // On screen, zoom included: for turning a click into a point of the source frame.
  const rect = video.getBoundingClientRect(), n = pack.panels.length;
  return { rect, n, w: rect.width / n, h: rect.height };
}
function layoutGeometry() {
  // Before the zoom's transform: the overlay canvas lives inside the zoomed stage.
  const width = video.offsetWidth, height = video.offsetHeight, n = pack.panels.length;
  return { rect: { width, height }, n, w: width / n, h: height };
}
video.addEventListener("mousemove", ev => {
  if (!zoomed) { const r = video.getBoundingClientRect(); mouse = [ev.clientX - r.left, ev.clientY - r.top]; }
});
function toggleZoom() {
  const stage = document.getElementById("stage");
  zoomed = !zoomed && mouse !== null;
  stage.style.transformOrigin = zoomed ? mouse[0] + "px " + mouse[1] + "px" : "";
  stage.style.transform = zoomed ? "scale(" + ZOOM + ")" : "";
}
function clickPoint(ev) {
  const g = panelGeometry(), x = ev.clientX - g.rect.left, y = ev.clientY - g.rect.top;
  const i = Math.min(g.n - 1, Math.floor(x / g.w)), camera = pack.panels[i];
  const [sw, sh] = pack.source_size[camera];
  return { camera, x: (x - i * g.w) / g.w * sw, y: y / g.h * sh };
}
function whoClick(ev) {
  const e = winTouches()[cur]; if (!e) return;
  video.pause(); loopStop = null;
  const f = win.start_aligned + currentFrame();
  if (Math.abs(f - e.aligned_frame) > pickReach) { alert("That frame is too far from the touch: press r to replay it."); return; }
  answer(e, Object.assign(clickPoint(ev), f !== e.aligned_frame ? { pick_frame: f } : {}));
}
video.addEventListener("click", ev => {
  if (mode === "who") { whoClick(ev); return; }
  // Optional: who touched it. The click goes to the nearest unclicked touch within half a second, else a new touch.
  if (!team) { alert("Press 1 or 2 first: the click records who made that touch."); return; }
  video.pause();
  const point = clickPoint(ev);
  const aligned = win.start_aligned + currentFrame();
  const open = winEvents().filter(e => e.kind === "touch" && !hasPick(e) && Math.abs(e.aligned_frame - aligned) <= 15);
  if (open.length) {
    const near = open.reduce((a, b) => Math.abs(a.aligned_frame - aligned) <= Math.abs(b.aligned_frame - aligned) ? a : b);
    Object.assign(near, point); selected = near.id; render(); save();
  } else {
    addEvent(Object.assign({ kind: "touch", aligned_frame: aligned, team }, point));
  }
});
function render() {
  frame = currentFrame();
  const aligned = win.start_aligned + frame;
  document.getElementById("clock").textContent = clock(aligned) + "  f" + aligned;
  const g = layoutGeometry();
  canvas.width = g.rect.width; canvas.height = g.rect.height;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const touches = winTouches(), current = mode === "who" ? touches[cur] : null;
  const prev = current ? previousEvent(current) : null;
  document.getElementById("pickcount").textContent =
    "answered " + touches.filter(hasPick).length + "/" + touches.length + (current ? " · touch " + (cur + 1) : "");
  if (prev && prev.kind === "touch" && prev.camera && Math.abs((prev.pick_frame ?? prev.aligned_frame) - aligned) <= pickReach) {
    const i = pack.panels.indexOf(prev.camera), [sw, sh] = pack.source_size[prev.camera];
    ctx.setLineDash([6, 5]); ctx.strokeStyle = prev.team === "A" ? "#ff5a5a" : "#4ea3ff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(i * g.w + prev.x / sw * g.w, prev.y / sh * g.h, 18, 0, 2 * Math.PI); ctx.stroke();
    ctx.setLineDash([]);
  }
  if (current) {
    const said = current.same_as_previous ? " · same as previous" : current.unseen ? " · cannot tell" : current.camera ? " · clicked" : "";
    const at = current.aligned_frame === aligned ? "  ◀ on the touch" : "";
    ctx.fillStyle = current.team === "A" ? "#ff5a5a" : "#4ea3ff"; ctx.font = "bold 24px system-ui";
    ctx.fillText("WHO? touch " + current.team + said + at, 16, g.rect.height - 16);
  }
  for (const e of winEvents()) {
    const d = Math.abs((e.pick_frame ?? e.aligned_frame) - aligned);
    if (d > 12) continue;
    ctx.globalAlpha = 1 - d / 14;
    if (e.kind === "stoppage") {
      ctx.fillStyle = "#f2c14e"; ctx.font = "bold 28px system-ui"; ctx.fillText("STOPPAGE", 20, 40); continue;
    }
    if (!e.camera) {
      ctx.fillStyle = e.team === "A" ? "#ff5a5a" : "#4ea3ff"; ctx.font = "bold 28px system-ui";
      ctx.fillText("TOUCH " + e.team, g.rect.width - 150, 40); continue;
    }
    const i = pack.panels.indexOf(e.camera), [sw, sh] = pack.source_size[e.camera];
    const cx = i * g.w + e.x / sw * g.w, cy = e.y / sh * g.h;
    ctx.strokeStyle = e.team === "A" ? "#ff5a5a" : "#4ea3ff"; ctx.lineWidth = e.id === selected ? 4 : 2;
    ctx.beginPath(); ctx.arc(cx, cy, 14, 0, 2 * Math.PI); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  const list = document.getElementById("events"); list.innerHTML = "";
  for (const e of winEvents()) {
    const row = document.createElement("div");
    row.className = "ev" + (e.id === selected ? " sel" : "");
    const who = e.camera ? "· " + e.camera : e.same_as_previous ? "· same" : e.unseen ? "· ?" : "";
    const what = e.kind === "stoppage" ? '<span class="stop">stoppage</span>' : '<span class="t' + e.team + '">touch ' + e.team + "</span> " + who;
    row.innerHTML = "<span>" + clock(e.aligned_frame) + "</span>" + what;
    row.onclick = () => {
      if (mode === "who" && e.kind === "touch") { goTouch(touches.indexOf(e)); return; }
      selected = e.id; seekFrame(e.aligned_frame - win.start_aligned); render();
    };
    list.appendChild(row);
  }
}
function whoKey(ev) {
  // Keys of the who-touched-it mode; false lets the shared keys (space, frame steps) through.
  const e = winTouches()[cur]; if (!e) return false;
  if (ev.key === "s") {
    const prev = previousEvent(e);
    if (!prev || prev.kind !== "touch") { alert("The previous mark is a stoppage, or there is none: click the player."); return true; }
    answer(e, { same_as_previous: true });
  } else if (ev.key === "n") { answer(e, { unseen: true }); }
  else if (ev.key === "r") { goTouch(cur); }
  else if (ev.key === "ArrowRight") { ev.preventDefault(); goTouch(cur + 1); }
  else if (ev.key === "ArrowLeft") { ev.preventDefault(); goTouch(cur - 1); }
  else if (ev.key === "Backspace" || ev.key === "Delete") { ev.preventDefault(); clearPick(e); render(); save(); }
  else if (ev.key === "1" || ev.key === "2") { e.team = ev.key === "1" ? "A" : "B"; render(); save(); }
  else if (ev.key === "z") { toggleZoom(); }
  else if (ev.key === "x") { /* stoppages are marked in the tap mode */ }
  else return false;
  return true;
}
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT") return;
  if (mode === "who" && whoKey(ev)) return;
  if (mode === "who" && [" ", ",", "."].includes(ev.key)) loopStop = null;  // the person took over the clip
  const f = currentFrame(), step = ev.shiftKey ? 5 : 1;
  if (ev.key === " ") { ev.preventDefault(); video.paused ? video.play() : video.pause(); }
  else if (ev.key === ",") { video.pause(); seekFrame(f - 1); }
  else if (ev.key === ".") { video.pause(); seekFrame(f + 1); }
  else if (ev.key === "ArrowLeft") { ev.preventDefault(); seekFrame(f - step * pack.fps); }
  else if (ev.key === "ArrowRight") { ev.preventDefault(); seekFrame(f + step * pack.fps); }
  else if (ev.key === "1" || ev.key === "2") {
    const t = ev.key === "1" ? "A" : "B"; setTeam(t);
    addEvent({ kind: "touch", aligned_frame: win.start_aligned + f, team: t });
  }
  else if (ev.key === "x") { addEvent({ kind: "stoppage", aligned_frame: win.start_aligned + f }); }
  else if (ev.key === "z") { const own = winEvents(); if (own.length) removeEvent(own.reduce((a, b) => (parseInt(a.id.slice(1)) > parseInt(b.id.slice(1)) ? a : b)).id); }
  else if ((ev.key === "Delete" || ev.key === "Backspace") && selected) { ev.preventDefault(); removeEvent(selected); }
});
document.querySelectorAll("[data-rate]").forEach(b => b.onclick = () => { video.playbackRate = parseFloat(b.dataset.rate); });
document.getElementById("done").onchange = ev => {
  const set = new Set(labels.done_windows); ev.target.checked ? set.add(win.id) : set.delete(win.id);
  labels.done_windows = [...set]; save();
};
function tick() {
  if (!win) return;
  if (mode === "who" && loopStop !== null && !video.paused && currentFrame() >= loopStop) {
    video.pause(); loopStop = null; seekFrame(loopRest);
  }
  render();
}
document.getElementById("modeTap").onclick = () => setMode("tap");
document.getElementById("modeWho").onclick = () => setMode("who");
video.addEventListener("seeked", tick);
video.addEventListener("loadeddata", tick);
window.addEventListener("resize", tick);
if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
  const loop = () => { tick(); video.requestVideoFrameCallback(loop); }; video.requestVideoFrameCallback(loop);
} else { setInterval(() => { if (!video.paused) tick(); }, 50); }
load();
</script>
</body>
</html>
"""


def make_handler(store: TouchLabelStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            if not self.path.startswith("/clips/"):
                print(f"{self.address_string()} - {fmt % args}")

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            self._send(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status)

        def _send_clip(self, path: Path) -> None:
            # Browsers seek a video with byte ranges; without 206 answers the clip cannot be scrubbed.
            size = path.stat().st_size
            span = parse_range(self.headers.get("Range"), size)
            start, end = span if span else (0, size - 1)
            self.send_response(206 if span else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if span:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/":
                    self._send(HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif parsed.path == "/api/state":
                    self._send_json(store.state())
                elif parsed.path.startswith("/clips/"):
                    self._send_clip(store.clip_path("clips/" + unquote(parsed.path[len("/clips/") :])))
                else:
                    self._send_json({"error": "Not found"}, status=404)
            except FileNotFoundError as exc:
                self._send_json({"error": f"Not found: {exc}"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/labels":
                self._send_json({"error": "Not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                self._send_json(store.save(payload))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the touch labelling page.")
    parser.add_argument("--pack-dir", type=Path, required=True, help="Folder with pack.json.")
    parser.add_argument("--labels-json", type=Path, default=None, help="Defaults to <pack-dir>/labels.json.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    store = TouchLabelStore(args.pack_dir, args.labels_json)
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(store))
    print("== Touch Labeller ==")
    print(f"pack={store.pack_dir / 'pack.json'} labels={store.labels_json}")
    print(f"url=http://{args.host}:{int(args.port)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping labeller.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
