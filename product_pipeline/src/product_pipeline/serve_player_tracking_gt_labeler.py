from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_path(value: Any, *, repo_root: Path, manifest_dir: Path) -> Path:
    raw = str(value or "").strip()
    if not raw:
        return Path("")
    path = Path(raw)
    if path.is_absolute():
        return path
    repo_candidate = repo_root / path
    if repo_candidate.exists():
        return repo_candidate
    manifest_candidate = manifest_dir / path
    if manifest_candidate.exists():
        return manifest_candidate
    return repo_candidate


def _bbox_xyxy(value: Any) -> List[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    x1, y1, x2, y2 = [_safe_float(item) for item in value]
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _person_predictions(payload: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    frames_payload = payload.get("frames", [])
    if not isinstance(frames_payload, list):
        raise ValueError("Detections JSON must contain a frames list.")

    predictions: Dict[int, List[Dict[str, Any]]] = {}
    for frame in frames_payload:
        if not isinstance(frame, dict):
            continue
        frame_index = _safe_int(frame.get("frame_index"), -1)
        if frame_index < 0:
            continue
        rows: List[Dict[str, Any]] = []
        for track in frame.get("tracks", []):
            if not isinstance(track, dict):
                continue
            if str(track.get("class_name", "")).lower() != "person":
                continue
            bbox = _bbox_xyxy(track.get("bbox_xyxy"))
            if bbox is None:
                continue
            rows.append(
                {
                    "bbox_xyxy": bbox,
                    "score": _safe_float(track.get("score"), 0.0),
                    "local_track_id": _safe_int(track.get("local_track_id"), -1),
                    "global_player_id": track.get("global_player_id"),
                }
            )
        predictions[frame_index] = rows
    return predictions


def _normalize_players(players: Any) -> List[Dict[str, Any]]:
    if not isinstance(players, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for player in players:
        if not isinstance(player, dict):
            continue
        gt_id = str(player.get("gt_id", "")).strip()
        if not gt_id:
            continue
        visibility = str(player.get("visibility", "visible")).strip().lower() or "visible"
        bbox = _bbox_xyxy(player.get("bbox_xyxy"))
        if visibility == "visible" and bbox is None:
            continue
        row: Dict[str, Any] = {
            "gt_id": gt_id,
            "visibility": visibility,
        }
        if bbox is not None:
            row["bbox_xyxy"] = [round(float(value), 2) for value in bbox]
        role = str(player.get("role", "")).strip()
        if role:
            row["role"] = role
        notes = str(player.get("notes", "")).strip()
        if notes:
            row["notes"] = notes
        normalized.append(row)
    return normalized


class PlayerGtLabelStore:
    def __init__(self, manifest_json: Path, *, repo_root: Path) -> None:
        self.manifest_json = manifest_json.resolve()
        self.repo_root = repo_root.resolve()
        self.manifest_dir = self.manifest_json.parent
        self.manifest = _load_json(self.manifest_json)
        clips_payload = self.manifest.get("clips", [])
        if not isinstance(clips_payload, list):
            raise ValueError(f"Manifest must contain a clips list: {manifest_json}")
        self.clips: Dict[str, Dict[str, Any]] = {}
        for clip in clips_payload:
            if not isinstance(clip, dict):
                continue
            clip_id = str(clip.get("clip_id", "")).strip()
            if not clip_id:
                continue
            gt_json = _resolve_path(clip.get("gt_json"), repo_root=self.repo_root, manifest_dir=self.manifest_dir)
            detections_json = _resolve_path(
                clip.get("detections_json"),
                repo_root=self.repo_root,
                manifest_dir=self.manifest_dir,
            )
            gt_payload = _load_json(gt_json)
            detections_payload = _load_json(detections_json)
            video_path = self._resolve_video_path(clip, gt_payload, detections_payload)
            self.clips[clip_id] = {
                "clip": dict(clip),
                "gt_json": gt_json,
                "detections_json": detections_json,
                "gt_payload": gt_payload,
                "detections_payload": detections_payload,
                "predictions_by_frame": _person_predictions(detections_payload),
                "video_path": video_path,
            }
        if not self.clips:
            raise ValueError(f"No clips found in manifest: {manifest_json}")

    def _resolve_video_path(
        self,
        clip: Dict[str, Any],
        gt_payload: Dict[str, Any],
        detections_payload: Dict[str, Any],
    ) -> Path:
        video_meta = detections_payload.get("video_meta", {})
        candidates = [
            clip.get("video"),
            gt_payload.get("video"),
        ]
        if isinstance(video_meta, dict):
            candidates.extend(
                [
                    video_meta.get("source_path"),
                    video_meta.get("input_video"),
                    video_meta.get("video_path"),
                ]
            )
        for candidate in candidates:
            path = _resolve_path(candidate, repo_root=self.repo_root, manifest_dir=self.manifest_dir)
            if path and path.exists():
                return path
        return Path("")

    def state(self) -> Dict[str, Any]:
        clips: List[Dict[str, Any]] = []
        for clip_id, info in sorted(self.clips.items()):
            gt_payload = info["gt_payload"]
            predictions_by_frame = info["predictions_by_frame"]
            frames = []
            for frame in gt_payload.get("frames", []):
                if not isinstance(frame, dict):
                    continue
                frame_index = _safe_int(frame.get("frame_index"), -1)
                if frame_index < 0:
                    continue
                players = _normalize_players(frame.get("players", []))
                frames.append(
                    {
                        "frame_index": frame_index,
                        "status": str(frame.get("status", "todo")),
                        "player_count": len(players),
                        "prediction_count": len(predictions_by_frame.get(frame_index, [])),
                        "notes": str(frame.get("notes", "")),
                    }
                )
            frames.sort(key=lambda row: int(row["frame_index"]))
            clips.append(
                {
                    "clip_id": clip_id,
                    "label": str(info["clip"].get("label", clip_id)),
                    "camera": str(info["clip"].get("camera", "")),
                    "side": str(info["clip"].get("side", "")),
                    "gt_json": str(info["gt_json"]),
                    "video_path": str(info["video_path"]),
                    "frames": frames,
                }
            )
        return {
            "manifest_json": str(self.manifest_json),
            "benchmark_set": str(self.manifest.get("benchmark_set", "")),
            "candidate_id": str(self.manifest.get("candidate_id", "")),
            "clips": clips,
        }

    def frame_data(self, clip_id: str, frame_index: int) -> Dict[str, Any]:
        info = self._clip_info(clip_id)
        gt_payload = info["gt_payload"]
        frame = self._gt_frame(gt_payload, frame_index)
        return {
            "clip_id": clip_id,
            "frame_index": int(frame_index),
            "status": str(frame.get("status", "todo")),
            "players": _normalize_players(frame.get("players", [])),
            "predictions": info["predictions_by_frame"].get(int(frame_index), []),
            "notes": str(frame.get("notes", "")),
        }

    def frame_jpeg(self, clip_id: str, frame_index: int) -> bytes:
        info = self._clip_info(clip_id)
        video_path = info["video_path"]
        if not video_path or not video_path.exists():
            raise FileNotFoundError(f"Source video not found for {clip_id}: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"Could not open video: {video_path}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"Could not read frame {frame_index} from {video_path}")
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise IOError(f"Could not encode frame {frame_index} from {video_path}")
            return encoded.tobytes()
        finally:
            cap.release()

    def update_frame(
        self,
        *,
        clip_id: str,
        frame_index: int,
        status: str,
        players: Any,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        info = self._clip_info(clip_id)
        gt_payload = info["gt_payload"]
        frame = self._gt_frame(gt_payload, frame_index)
        normalized_status = str(status or "todo").strip().lower()
        if normalized_status not in {"todo", "labeled"}:
            raise ValueError("status must be 'todo' or 'labeled'")

        normalized_players = _normalize_players(players)
        frame["status"] = normalized_status
        frame["players"] = normalized_players
        if notes is not None:
            frame["notes"] = str(notes)
        self._write_gt(info["gt_json"], gt_payload)
        return self.frame_data(clip_id, frame_index)

    def _clip_info(self, clip_id: str) -> Dict[str, Any]:
        if clip_id not in self.clips:
            raise KeyError(f"Unknown clip_id: {clip_id}")
        return self.clips[clip_id]

    @staticmethod
    def _gt_frame(gt_payload: Dict[str, Any], frame_index: int) -> Dict[str, Any]:
        frames = gt_payload.setdefault("frames", [])
        if not isinstance(frames, list):
            raise ValueError("GT JSON frames must be a list.")
        for frame in frames:
            if isinstance(frame, dict) and _safe_int(frame.get("frame_index"), -1) == int(frame_index):
                return frame
        frame = {"frame_index": int(frame_index), "status": "todo", "players": []}
        frames.append(frame)
        frames.sort(key=lambda row: _safe_int(row.get("frame_index"), -1) if isinstance(row, dict) else -1)
        return frame

    @staticmethod
    def _write_gt(path: Path, payload: Dict[str, Any]) -> None:
        backup_path = path.with_suffix(path.suffix + ".bak")
        if not backup_path.exists() and path.exists():
            backup_path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Skillytics Player GT Labeler</title>
  <style>
    :root { color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f7f5ef; color: #181713; }
    header { padding: 12px 18px; background: #191714; color: white; display: flex; gap: 14px; align-items: center; }
    header strong { font-size: 16px; }
    select, input, button { font: inherit; }
    button { border: 1px solid #c8b88b; background: #fffaf0; border-radius: 6px; padding: 6px 10px; cursor: pointer; }
    button.primary { background: #c89d30; color: #191714; border-color: #a87f18; font-weight: 700; }
    main { display: grid; grid-template-columns: 310px 1fr 330px; min-height: calc(100vh - 54px); }
    aside { padding: 12px; overflow: auto; border-right: 1px solid #ddd2b8; }
    section { padding: 12px; overflow: auto; }
    .frame-row {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      padding: 6px 8px;
      border-radius: 6px;
      cursor: pointer;
    }
    .frame-row:hover, .frame-row.active { background: #efe2bd; }
    .frame-row.labeled { color: #176031; }
    .frame-row.todo { color: #7a4d00; }
    #canvasWrap { position: relative; width: fit-content; max-width: 100%; background: #222; }
    canvas { max-width: 100%; height: auto; display: block; }
    .panel { background: white; border: 1px solid #ddd2b8; border-radius: 8px; padding: 10px; margin-bottom: 10px; }
    .muted { color: #6b6254; font-size: 13px; }
    .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .row input { width: 86px; padding: 5px; }
    .pred, .player { border-top: 1px solid #eee2c8; padding: 7px 0; }
    .player.selected { background: #fff2c4; }
    kbd { background: #eee4cc; border-radius: 4px; padding: 1px 5px; }
  </style>
</head>
<body>
  <header>
    <strong>Player GT Labeler</strong>
    <label>Clip <select id="clipSelect"></select></label>
    <button id="prevBtn">Prev</button>
    <button id="nextBtn">Next</button>
    <button id="saveBtn" class="primary">Save labeled</button>
    <button id="todoBtn">Mark todo</button>
    <span id="statusText"></span>
  </header>
  <main>
    <aside>
      <div class="panel">
        <div class="muted">Frames</div>
        <div id="frameList"></div>
      </div>
    </aside>
    <section>
      <div class="panel row">
        <label>GT ID <input id="gtId" value="p01"></label>
        <span class="muted">
          Click a green detector box to add it. Drag around a missed player to add a manual box.
        </span>
      </div>
      <div id="canvasWrap"><canvas id="canvas"></canvas></div>
    </section>
    <aside>
      <div class="panel">
        <div><strong id="frameTitle">Frame</strong></div>
        <div class="muted" id="frameNotes"></div>
      </div>
      <div class="panel">
        <strong>Current GT players</strong>
        <div id="players"></div>
      </div>
      <div class="panel">
        <strong>Predictions</strong>
        <div class="muted">
          Click a green box on the image, or click Add here, to convert a detector box into GT.
          Drag on the image only when the detector missed a player.
        </div>
        <div id="predictions"></div>
      </div>
      <div class="panel muted">
        Shortcuts: <kbd>s</kbd> save, <kbd>n</kbd> next, <kbd>p</kbd> prev, <kbd>d</kbd> delete selected.
      </div>
    </aside>
  </main>
<script>
let state = null;
let currentClip = null;
let currentFrameIndex = null;
let frameData = null;
let image = new Image();
let players = [];
let selectedPlayer = -1;
let drawing = null;
let pointerDown = null;
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(await res.text());
  return await res.json();
}

function boxText(box) {
  return box.map(v => Math.round(v)).join(', ');
}

function setStatus(message) {
  document.getElementById('statusText').textContent = message;
}

function currentClipState() {
  return state.clips.find(c => c.clip_id === currentClip);
}

async function loadState() {
  state = await api('/api/state');
  const select = document.getElementById('clipSelect');
  select.innerHTML = '';
  for (const clip of state.clips) {
    const opt = document.createElement('option');
    opt.value = clip.clip_id;
    opt.textContent = `${clip.clip_id} (${clip.frames.length})`;
    select.appendChild(opt);
  }
  select.onchange = () => selectClip(select.value);
  selectClip(state.clips[0].clip_id);
}

function selectClip(clipId) {
  currentClip = clipId;
  const clip = currentClipState();
  currentFrameIndex = clip.frames[0].frame_index;
  renderFrameList();
  loadFrame();
}

function renderFrameList() {
  const list = document.getElementById('frameList');
  const clip = currentClipState();
  list.innerHTML = '';
  for (const frame of clip.frames) {
    const row = document.createElement('div');
    row.className = `frame-row ${frame.status}`;
    if (frame.frame_index === currentFrameIndex) row.classList.add('active');
    row.innerHTML = `<span>f${frame.frame_index}</span><span>${frame.status} · ` +
      `${frame.player_count}/${frame.prediction_count}</span>`;
    row.onclick = () => { currentFrameIndex = frame.frame_index; loadFrame(); renderFrameList(); };
    list.appendChild(row);
  }
}

async function loadFrame() {
  selectedPlayer = -1;
  frameData = await api(`/api/frame-data?clip_id=${encodeURIComponent(currentClip)}&frame_index=${currentFrameIndex}`);
  players = JSON.parse(JSON.stringify(frameData.players || []));
  image = new Image();
  image.onload = () => {
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    draw();
  };
  image.src = `/api/frame.jpg?clip_id=${encodeURIComponent(currentClip)}` +
    `&frame_index=${currentFrameIndex}&t=${Date.now()}`;
  renderSidebars();
}

function renderSidebars() {
  document.getElementById('frameTitle').textContent = `${currentClip} · frame ${currentFrameIndex}`;
  document.getElementById('frameNotes').textContent = frameData.notes || '';
  const playerBox = document.getElementById('players');
  playerBox.innerHTML = '';
  players.forEach((player, idx) => {
    const div = document.createElement('div');
    div.className = `player ${idx === selectedPlayer ? 'selected' : ''}`;
    div.innerHTML = `<strong>${player.gt_id}</strong> ${boxText(player.bbox_xyxy || [])}
      <button data-idx="${idx}" class="sel">Select</button>
      <button data-idx="${idx}" class="del">Delete</button>`;
    div.querySelector('.sel').onclick = () => { selectedPlayer = idx; renderSidebars(); draw(); };
    div.querySelector('.del').onclick = () => {
      players.splice(idx, 1);
      selectedPlayer = -1;
      renderSidebars();
      draw();
    };
    playerBox.appendChild(div);
  });
  const predBox = document.getElementById('predictions');
  predBox.innerHTML = '';
  (frameData.predictions || []).forEach((pred, idx) => {
    const div = document.createElement('div');
    div.className = 'pred';
    div.innerHTML = `L${pred.local_track_id} score=${pred.score.toFixed(2)} ${boxText(pred.bbox_xyxy)}
      <button data-idx="${idx}">Add as GT</button>`;
    div.querySelector('button').onclick = () => addPlayer(pred.bbox_xyxy);
    predBox.appendChild(div);
  });
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, 0, 0);
  for (const pred of frameData.predictions || []) drawBox(pred.bbox_xyxy, '#39c46a', `L${pred.local_track_id}`);
  players.forEach((player, idx) => {
    drawBox(player.bbox_xyxy, idx === selectedPlayer ? '#ffb000' : '#1f73ff', player.gt_id);
  });
  if (drawing) drawBox([drawing.x1, drawing.y1, drawing.x2, drawing.y2], '#ff4b4b', 'new');
}

function drawBox(box, color, label) {
  if (!box || box.length !== 4) return;
  const [x1, y1, x2, y2] = box;
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.fillStyle = color;
  ctx.font = '18px sans-serif';
  ctx.fillText(label, x1 + 4, Math.max(20, y1 - 6));
}

function containsPoint(box, point, padding=4) {
  if (!box || box.length !== 4) return false;
  return point.x >= box[0] - padding && point.x <= box[2] + padding &&
    point.y >= box[1] - padding && point.y <= box[3] + padding;
}

function hitPlayer(point) {
  for (let idx = players.length - 1; idx >= 0; idx--) {
    if (containsPoint(players[idx].bbox_xyxy, point)) return idx;
  }
  return -1;
}

function hitPrediction(point) {
  const predictions = frameData.predictions || [];
  for (let idx = 0; idx < predictions.length; idx++) {
    if (containsPoint(predictions[idx].bbox_xyxy, point)) return predictions[idx];
  }
  return null;
}

function canvasPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (evt.clientX - rect.left) * canvas.width / rect.width,
    y: (evt.clientY - rect.top) * canvas.height / rect.height
  };
}

canvas.onmousedown = evt => {
  pointerDown = canvasPoint(evt);
  drawing = null;
};
canvas.onmousemove = evt => {
  if (!pointerDown) return;
  const p = canvasPoint(evt);
  const dx = Math.abs(p.x - pointerDown.x);
  const dy = Math.abs(p.y - pointerDown.y);
  if (!drawing && Math.max(dx, dy) < 5) return;
  if (!drawing) drawing = {x1: pointerDown.x, y1: pointerDown.y, x2: p.x, y2: p.y};
  drawing.x2 = p.x;
  drawing.y2 = p.y;
  draw();
};
canvas.onmouseup = evt => {
  const p = canvasPoint(evt);
  if (!pointerDown) return;
  const dx = Math.abs(p.x - pointerDown.x);
  const dy = Math.abs(p.y - pointerDown.y);
  if (Math.max(dx, dy) < 5) {
    const playerIdx = hitPlayer(p);
    if (playerIdx >= 0) {
      selectedPlayer = playerIdx;
      setStatus(`Selected ${players[playerIdx].gt_id}`);
      renderSidebars();
      draw();
    } else {
      const prediction = hitPrediction(p);
      if (prediction) addPlayer(prediction.bbox_xyxy);
      else setStatus('Click a green detector box, or drag to draw a missed player.');
    }
    pointerDown = null;
    drawing = null;
    return;
  }
  drawing = {x1: pointerDown.x, y1: pointerDown.y, x2: p.x, y2: p.y};
  normalizeDrawing();
  if (Math.abs(drawing.x2 - drawing.x1) >= 4 && Math.abs(drawing.y2 - drawing.y1) >= 4) {
    addPlayer([drawing.x1, drawing.y1, drawing.x2, drawing.y2]);
  }
  pointerDown = null;
  drawing = null;
  draw();
};

function normalizeDrawing() {
  if (!drawing) return;
  const x1 = Math.min(drawing.x1, drawing.x2);
  const y1 = Math.min(drawing.y1, drawing.y2);
  const x2 = Math.max(drawing.x1, drawing.x2);
  const y2 = Math.max(drawing.y1, drawing.y2);
  drawing = {x1, y1, x2, y2};
}

function addPlayer(box) {
  const gtId = document.getElementById('gtId').value.trim();
  if (!gtId) { alert('Enter a GT ID first, like p01'); return; }
  if (!box || box.length !== 4) return;
  if (players.some(player => player.gt_id === gtId)) {
    alert(`${gtId} is already used in this frame. Change GT ID or delete the old box first.`);
    return;
  }
  players.push({gt_id: gtId, visibility: 'visible', bbox_xyxy: box.map(v => Math.round(v * 100) / 100)});
  selectedPlayer = players.length - 1;
  setStatus(`Added ${gtId}. Click Save labeled when this frame is done.`);
  renderSidebars();
  draw();
}

async function save(status='labeled') {
  const body = {clip_id: currentClip, frame_index: currentFrameIndex, status, players};
  frameData = await api('/api/frame-label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  players = JSON.parse(JSON.stringify(frameData.players || []));
  document.getElementById('statusText').textContent = `Saved frame ${currentFrameIndex}`;
  await loadStatePreserve();
}

async function loadStatePreserve() {
  const clipId = currentClip;
  const frameIndex = currentFrameIndex;
  state = await api('/api/state');
  currentClip = clipId;
  currentFrameIndex = frameIndex;
  renderFrameList();
  renderSidebars();
  draw();
}

function step(delta) {
  const frames = currentClipState().frames;
  const idx = frames.findIndex(f => f.frame_index === currentFrameIndex);
  const next = Math.max(0, Math.min(frames.length - 1, idx + delta));
  currentFrameIndex = frames[next].frame_index;
  renderFrameList();
  loadFrame();
}

document.getElementById('saveBtn').onclick = () => save('labeled');
document.getElementById('todoBtn').onclick = () => save('todo');
document.getElementById('prevBtn').onclick = () => step(-1);
document.getElementById('nextBtn').onclick = () => step(1);
document.onkeydown = evt => {
  if (evt.target.tagName === 'INPUT') return;
  if (evt.key === 's') save('labeled');
  if (evt.key === 'n') step(1);
  if (evt.key === 'p') step(-1);
  if (evt.key === 'd' && selectedPlayer >= 0) {
    players.splice(selectedPlayer, 1);
    selectedPlayer = -1;
    renderSidebars();
    draw();
  }
};

loadState().catch(err => alert(err.message));
</script>
</body>
</html>
"""


def make_handler(store: PlayerGtLabelStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} - {fmt % args}")

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, content_type: str = "text/html; charset=utf-8") -> None:
            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, exc: Exception, status: int = 400) -> None:
            self._send_json({"error": str(exc)}, status=status)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/":
                    self._send_text(HTML)
                    return
                if parsed.path == "/api/state":
                    self._send_json(store.state())
                    return
                if parsed.path == "/api/frame-data":
                    qs = parse_qs(parsed.query)
                    clip_id = qs.get("clip_id", [""])[0]
                    frame_index = _safe_int(qs.get("frame_index", ["-1"])[0], -1)
                    self._send_json(store.frame_data(clip_id, frame_index))
                    return
                if parsed.path == "/api/frame.jpg":
                    qs = parse_qs(parsed.query)
                    clip_id = qs.get("clip_id", [""])[0]
                    frame_index = _safe_int(qs.get("frame_index", ["-1"])[0], -1)
                    body = store.frame_jpeg(clip_id, frame_index)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_error_json(ValueError("Not found"), status=404)
            except Exception as exc:
                self._send_error_json(exc)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path != "/api/frame-label":
                    self._send_error_json(ValueError("Not found"), status=404)
                    return
                length = _safe_int(self.headers.get("Content-Length"), 0)
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                result = store.update_frame(
                    clip_id=str(payload.get("clip_id", "")),
                    frame_index=_safe_int(payload.get("frame_index"), -1),
                    status=str(payload.get("status", "todo")),
                    players=payload.get("players", []),
                    notes=payload.get("notes"),
                )
                self._send_json(result)
            except Exception as exc:
                self._send_error_json(exc)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a local player GT labeling helper.")
    parser.add_argument("--manifest-json", type=Path, required=True, help="Player GT pack manifest JSON.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8787, help="Bind port.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repo root for resolving relative manifest paths.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {args.manifest_json}")
    store = PlayerGtLabelStore(args.manifest_json, repo_root=args.repo_root)
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(store))
    url = f"http://{args.host}:{int(args.port)}"
    print("== Player Tracking GT Labeler ==")
    print(f"manifest={args.manifest_json}")
    print(f"url={url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping labeler.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
