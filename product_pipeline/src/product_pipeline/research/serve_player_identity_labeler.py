"""Serve a local page for labelling a player identity pack (see ``build_player_identity_label_pack``).

Crops are shown one pipeline id at a time; a person picks a real player from the roster and paints the crops.
Labels are saved to ``labels.json`` beside ``pack.json`` on every change: written atomically, the previous version
kept as ``labels.json.bak``, and a snapshot under ``labels_history/`` at most every ten minutes.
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

LABELS_SCHEMA = "player_identity_labels/1"
SPECIAL_LABELS = {
    "ref": "Referee",
    "other": "Not a player",
    "unsure": "Can't tell",
    "multi": "Two people / part of one",
}
TEAMS = ("A", "B", "")
ROSTER_ID = re.compile(r"^p\d{2,3}$")
SNAPSHOT_EVERY_S = 600


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def empty_labels() -> Dict[str, Any]:
    return {"schema": LABELS_SCHEMA, "roster": [], "crops": {}, "updated_at_utc": None}


def validate_labels(payload: Any, crop_ids: set[str]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Labels must be an object")
    roster_in = payload.get("roster", [])
    if not isinstance(roster_in, list):
        raise ValueError("roster must be a list")
    roster: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for entry in roster_in:
        if not isinstance(entry, dict):
            raise ValueError("Each roster entry must be an object")
        player_id = str(entry.get("id", "")).strip()
        if not ROSTER_ID.match(player_id) or player_id in seen:
            raise ValueError(f"Bad or repeated roster id: {player_id!r}")
        team = str(entry.get("team", "") or "")
        if team not in TEAMS:
            raise ValueError(f"Team must be A, B or empty, not {team!r}")
        seen.add(player_id)
        roster.append(
            {
                "id": player_id,
                "name": str(entry.get("name", "")).strip()[:40] or player_id,
                "team": team,
                "note": str(entry.get("note", "") or "")[:200],
            }
        )
    crops_in = payload.get("crops", {})
    if not isinstance(crops_in, dict):
        raise ValueError("crops must be an object of crop_id -> label")
    crops: Dict[str, str] = {}
    for crop_id, label in crops_in.items():
        if crop_id not in crop_ids:
            raise ValueError(f"Unknown crop id: {crop_id}")
        label = str(label)
        if label not in seen and label not in SPECIAL_LABELS:
            raise ValueError(f"Crop {crop_id} has an unknown label {label!r}")
        crops[crop_id] = label
    return {"schema": LABELS_SCHEMA, "roster": roster, "crops": crops}


def label_progress(labels: Dict[str, Any], pack: Dict[str, Any]) -> Dict[str, Any]:
    crops = labels.get("crops", {})
    side_frame: Dict[tuple, List[str]] = {}
    by_id = {c["crop_id"]: c for c in pack["crops"]}
    for crop_id, label in crops.items():
        if label in SPECIAL_LABELS:
            continue
        crop = by_id[crop_id]
        side_frame.setdefault((crop["side"], crop["frame_index"], label), []).append(crop_id)
    conflicts = sorted(cid for ids in side_frame.values() if len(ids) > 1 for cid in ids)
    return {"labelled": len(crops), "total": len(pack["crops"]), "conflict_crop_ids": conflicts}


class PlayerIdentityLabelStore:
    def __init__(self, pack_dir: Path, labels_json: Optional[Path] = None) -> None:
        self.pack_dir = pack_dir.resolve()
        self.pack = _load_json(self.pack_dir / "pack.json")
        self.crop_ids = {c["crop_id"] for c in self.pack["crops"]}
        self.labels_json = labels_json or (self.pack_dir / "labels.json")
        if self.labels_json.exists():
            stored = _load_json(self.labels_json)
            self.labels = validate_labels(stored, self.crop_ids) | {"updated_at_utc": stored.get("updated_at_utc")}
        else:
            self.labels = empty_labels()

    def state(self) -> Dict[str, Any]:
        return {
            "frames": self.pack["frames"],
            "crops": self.pack["crops"],
            "groups": self.pack["groups"],
            "every_seconds": self.pack.get("every_seconds"),
            "special_labels": SPECIAL_LABELS,
            "labels": self.labels,
            "progress": label_progress(self.labels, self.pack),
        }

    def save(self, payload: Any) -> Dict[str, Any]:
        labels = validate_labels(payload, self.crop_ids)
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

    def file_path(self, rel: str) -> Path:
        path = (self.pack_dir / rel).resolve()
        if self.pack_dir not in path.parents or path.suffix.lower() != ".jpg" or not path.is_file():
            raise FileNotFoundError(rel)
        return path


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Player Identity Labeller</title>
<style>
  :root { color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --bg: #f6f4ee; --ink: #1b1a17; --muted: #6d675c; --line: #ddd5c2; --card: #fff;
    --team-a: #d9480f; --team-b: #1864ab; --none: #5c5f66; --hot: #f0b429; --bad: #e03131; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-size: 14px; }
  header { position: sticky; top: 0; z-index: 5; display: flex; gap: 16px; align-items: center;
    padding: 10px 16px; background: #1b1a17; color: #fff; }
  header strong { font-size: 15px; }
  header .grow { flex: 1; }
  .bar { width: 220px; height: 8px; background: #3a3833; border-radius: 4px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--hot); }
  #saveState.err { color: #ff8787; font-weight: 700; }
  #conflicts { color: #ffa8a8; }
  main { display: grid; grid-template-columns: 270px 1fr 230px; height: calc(100vh - 46px); }
  aside, section { overflow: auto; padding: 12px; }
  aside.left { border-right: 1px solid var(--line); }
  aside.right { border-left: 1px solid var(--line); }
  h3 { margin: 14px 0 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .chip { display: flex; gap: 8px; align-items: center; padding: 5px 6px; border-radius: 8px; cursor: pointer;
    border: 2px solid transparent; background: var(--card); margin-bottom: 5px; }
  .chip.active { border-color: var(--hot); background: #fff6db; }
  .chip .thumb { width: 30px; height: 44px; border-radius: 4px; background: #e9e4d6 center/cover no-repeat; flex: none; }
  .chip .name { flex: 1; font-weight: 600; }
  .chip .count { color: var(--muted); font-variant-numeric: tabular-nums; }
  .chip .key { font-size: 11px; color: var(--muted); border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; }
  .stripe { width: 5px; align-self: stretch; border-radius: 3px; flex: none; }
  .add { display: flex; gap: 6px; margin-top: 6px; }
  .add input { flex: 1; min-width: 0; padding: 5px; }
  button, select, input { font: inherit; }
  button { border: 1px solid #c9bd9b; background: #fffaf0; border-radius: 6px; padding: 5px 9px; cursor: pointer; }
  button.primary { background: var(--hot); border-color: #c99212; font-weight: 700; }
  .help { color: var(--muted); font-size: 12.5px; line-height: 1.5; }
  kbd { background: #ece5d2; border-radius: 4px; padding: 0 5px; font-size: 12px; }
  .ghead { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
  .ghead .title { font-size: 17px; font-weight: 700; }
  .ghead .meta { color: var(--muted); }
  .grid { display: flex; flex-wrap: wrap; gap: 6px; user-select: none; }
  .tile { position: relative; background: #222; border-radius: 6px; overflow: hidden; cursor: crosshair;
    border: 3px solid transparent; }
  .tile img { display: block; height: var(--tile-h, 140px); width: auto; pointer-events: none; }
  .tile .box { position: absolute; border: 1.5px solid rgba(255, 236, 153, .9); pointer-events: none; }
  .tile .when { position: absolute; top: 2px; left: 3px; font-size: 11px; color: #fff;
    text-shadow: 0 0 3px #000, 0 0 3px #000; }
  .tile .tag { position: absolute; left: 0; right: 0; bottom: 0; font-size: 11.5px; font-weight: 700; color: #fff;
    padding: 2px 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tile.conflict { border-color: var(--bad); }
  .tile.flash { border-color: var(--hot); }
  .glist .g { display: flex; justify-content: space-between; gap: 6px; padding: 4px 6px; border-radius: 6px; cursor: pointer; }
  .glist .g:hover, .glist .g.active { background: #efe4c4; }
  .glist .g.done { color: #2b8a3e; }
  .glist .g .n { font-variant-numeric: tabular-nums; color: var(--muted); }
  #modal { position: fixed; inset: 0; background: rgba(0,0,0,.78); display: none; z-index: 20;
    align-items: center; justify-content: center; flex-direction: column; gap: 8px; }
  #modal canvas { max-width: 96vw; max-height: 88vh; }
  #modal .cap { color: #fff; }
</style>
</head>
<body>
<header>
  <strong>Player identity</strong>
  <div class="bar"><div id="barFill" style="width:0%"></div></div>
  <span id="progressText"></span>
  <span id="conflicts"></span>
  <span class="grow"></span>
  <label>Tile size <input id="tileSize" type="range" min="90" max="240" value="140"></label>
  <span id="saveState">Loading…</span>
</header>
<main>
  <aside class="left">
    <h3>Paint with</h3>
    <div id="roster"></div>
    <div class="add">
      <input id="newName" placeholder="Player name or number">
      <select id="newTeam"><option value="A">A</option><option value="B">B</option><option value="">–</option></select>
      <button id="addBtn">Add</button>
    </div>
    <h3>Not a player</h3>
    <div id="specials"></div>
    <h3>How to</h3>
    <div class="help">
      Each row of crops is one id the pipeline gave a person. Add the real players as you meet them
      (team A / B by kit), pick one, then click or drag across crops to paint them.<br>
      <kbd>1</kbd>–<kbd>9</kbd> <kbd>0</kbd> pick a player · <kbd>R</kbd> ref · <kbd>O</kbd> not a player ·
      <kbd>U</kbd> can't tell · <kbd>M</kbd> two people<br>
      <kbd>F</kbd> paint every unlabelled crop here · right-click clears a crop ·
      <kbd>Shift</kbd>+click shows the whole frame · <kbd>⌘Z</kbd> undo ·
      <kbd>N</kbd>/<kbd>P</kbd> next / previous id · <kbd>J</kbd> next unfinished id.<br>
      Red outline: the same player twice in one frame of one camera.
    </div>
  </aside>
  <section>
    <div class="ghead">
      <span class="title" id="gTitle"></span>
      <span class="meta" id="gMeta"></span>
      <button class="primary" id="fillBtn">Paint unlabelled (F)</button>
      <label><input type="checkbox" id="onlyTodo"> Unlabelled only</label>
    </div>
    <div class="grid" id="grid"></div>
  </section>
  <aside class="right">
    <h3>Pipeline ids</h3>
    <div class="glist" id="glist"></div>
  </aside>
</main>
<div id="modal"><canvas id="ctxCanvas"></canvas><div class="cap" id="ctxCap"></div></div>
<script>
let S = null, labels = null, cropById = {}, groupIdx = 0, active = null;
let undoStack = [], painting = false, paintOp = null, saveTimer = null, conflictSet = new Set();
const SPECIAL_KEYS = {r: 'ref', o: 'other', u: 'unsure', m: 'multi'};

async function api(path, opts) {
  const res = await fetch(path, opts);
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || res.statusText);
  return body;
}
function fmtTime(s) { const m = Math.floor(s / 60); return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`; }
function rosterById() { return Object.fromEntries(labels.roster.map(p => [p.id, p])); }
function labelName(l) { if (!l) return ''; if (S.special_labels[l]) return S.special_labels[l]; return (rosterById()[l] || {}).name || l; }
const COLORS = {A: '#d9480f', B: '#1864ab', special: '#5c5f66', none: '#7048e8'};
function labelColor(l) {
  if (!l) return 'transparent';
  if (S.special_labels[l]) return COLORS.special;
  const p = rosterById()[l]; return COLORS[p && p.team] || COLORS.none;
}
function counts() { const c = {}; for (const l of Object.values(labels.crops)) c[l] = (c[l] || 0) + 1; return c; }
// The first crop painted as this label (labels keep the order they were made in) is the player's reference picture.
function firstCrop(l) { for (const [id, v] of Object.entries(labels.crops)) if (v === l) return cropById[id]; return null; }

function renderRoster() {
  const box = document.getElementById('roster'); box.innerHTML = '';
  const c = counts();
  const ordered = [...labels.roster].sort((a, b) => (a.team || 'Z').localeCompare(b.team || 'Z'));
  ordered.forEach(p => {
    const i = labels.roster.indexOf(p);
    const fc = firstCrop(p.id);
    const div = document.createElement('div');
    div.className = 'chip' + (active === p.id ? ' active' : '');
    div.innerHTML = `<span class="stripe" style="background:${labelColor(p.id)}"></span>
      <span class="thumb" style="${fc ? `background-image:url('/files/${fc.image}')` : ''}"></span>
      <span class="name"></span><span class="count">${c[p.id] || 0}</span>
      ${i < 10 ? `<span class="key">${(i + 1) % 10}</span>` : ''}`;
    div.querySelector('.name').textContent = `${p.name}${p.team ? ' · ' + p.team : ''}`;
    div.onclick = () => { active = p.id; renderRoster(); renderSpecials(); };
    div.ondblclick = () => {
      const name = prompt('Name for this player', p.name); if (name === null) return;
      const team = prompt('Team (A, B or empty)', p.team); if (team === null) return;
      p.name = name.trim() || p.id; p.team = ['A', 'B'].includes(team.trim().toUpperCase()) ? team.trim().toUpperCase() : '';
      changed(); renderAll();
    };
    box.appendChild(div);
  });
}
function renderSpecials() {
  const box = document.getElementById('specials'); box.innerHTML = '';
  const c = counts();
  for (const [key, name] of Object.entries(S.special_labels)) {
    const div = document.createElement('div');
    div.className = 'chip' + (active === key ? ' active' : '');
    const k = Object.entries(SPECIAL_KEYS).find(([, v]) => v === key)[0].toUpperCase();
    div.innerHTML = `<span class="stripe" style="background:${COLORS.special}"></span><span class="name">${name}</span>
      <span class="count">${c[key] || 0}</span><span class="key">${k}</span>`;
    div.onclick = () => { active = key; renderRoster(); renderSpecials(); };
    box.appendChild(div);
  }
}
function groupDone(g) { return g.crop_ids.every(id => labels.crops[id]); }
function groupLabelled(g) { return g.crop_ids.filter(id => labels.crops[id]).length; }
function renderGroupList() {
  const box = document.getElementById('glist'); box.innerHTML = '';
  S.groups.forEach((g, i) => {
    const div = document.createElement('div');
    div.className = 'g' + (i === groupIdx ? ' active' : '') + (groupDone(g) ? ' done' : '');
    const name = g.global_player_id === null ? 'No id' : `Id ${g.global_player_id}`;
    div.innerHTML = `<span>${name}${g.in_player_metrics ? '' : ' ·'}</span><span class="n">${groupLabelled(g)}/${g.crop_ids.length}</span>`;
    div.title = g.in_player_metrics ? 'Has a row in the player stats' : 'Not in the player stats';
    div.onclick = () => { groupIdx = i; renderAll(); document.querySelector('section').scrollTop = 0; };
    box.appendChild(div);
  });
}
function renderGroup() {
  const g = S.groups[groupIdx];
  document.getElementById('gTitle').textContent = g.global_player_id === null
    ? 'Boxes the pipeline gave no id' : `Pipeline id ${g.global_player_id}`;
  const c = {}; for (const id of g.crop_ids) { const l = labels.crops[id]; if (l) c[l] = (c[l] || 0) + 1; }
  const mix = Object.entries(c).sort((a, b) => b[1] - a[1]).map(([l, n]) => `${labelName(l)} ${n}`).join(', ');
  const seen = g.observed_time_s ? ` · in stats, seen ${(g.observed_time_s / 60).toFixed(1)} min` : (g.in_player_metrics ? ' · in stats' : '');
  document.getElementById('gMeta').textContent =
    `${groupIdx + 1} of ${S.groups.length} · ${g.crop_ids.length} crops · cameras ${g.sides.join('+')}${seen}` + (mix ? ` · ${mix}` : '');
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  const onlyTodo = document.getElementById('onlyTodo').checked;
  for (const id of g.crop_ids) {
    if (onlyTodo && labels.crops[id]) continue;
    const crop = cropById[id];
    const l = labels.crops[id];
    const div = document.createElement('div');
    div.className = 'tile' + (conflictSet.has(id) ? ' conflict' : '');
    div.dataset.crop = id;
    const [cx1, cy1, cx2, cy2] = crop.crop_xyxy || crop.bbox_xyxy;
    div.innerHTML = `<img loading="lazy" style="aspect-ratio:${cx2 - cx1}/${cy2 - cy1}" src="/files/${crop.image}">${boxOverlay(crop)}<span class="when">${crop.side[0].toUpperCase()} ${fmtTime(crop.time_s)}</span>
      <span class="tag" style="background:${labelColor(l)}"></span>`;
    div.querySelector('.tag').textContent = labelName(l);
    grid.appendChild(div);
  }
}
function boxOverlay(crop) {
  const [cx1, cy1, cx2, cy2] = crop.crop_xyxy || crop.bbox_xyxy; const [x1, y1, x2, y2] = crop.bbox_xyxy;
  const w = cx2 - cx1, h = cy2 - cy1, pct = v => `${(100 * v).toFixed(2)}%`;
  return `<span class="box" style="left:${pct((x1 - cx1) / w)};top:${pct((y1 - cy1) / h)};` +
    `width:${pct((x2 - x1) / w)};height:${pct((y2 - y1) / h)}"></span>`;
}
function renderProgress(progress) {
  const p = progress || {labelled: Object.keys(labels.crops).length, total: S.crops.length, conflict_crop_ids: [...conflictSet]};
  conflictSet = new Set(p.conflict_crop_ids);
  document.getElementById('barFill').style.width = `${(100 * p.labelled / p.total).toFixed(1)}%`;
  document.getElementById('progressText').textContent = `${p.labelled} / ${p.total} crops`;
  document.getElementById('conflicts').textContent = conflictSet.size ? `${conflictSet.size} in conflict` : '';
}
function localConflicts() {
  const seen = {};
  for (const [id, l] of Object.entries(labels.crops)) {
    if (S.special_labels[l]) continue;
    const c = cropById[id]; const k = `${c.side}|${c.frame_index}|${l}`;
    (seen[k] = seen[k] || []).push(id);
  }
  conflictSet = new Set(Object.values(seen).filter(v => v.length > 1).flat());
}
function renderAll() { localConflicts(); renderRoster(); renderSpecials(); renderGroupList(); renderGroup(); renderProgress(); }

function setLabel(id, value) {
  const prev = labels.crops[id];
  if (prev === value) return;
  if (paintOp && !(id in paintOp)) paintOp[id] = prev;
  if (value) labels.crops[id] = value; else delete labels.crops[id];
}
function beginOp() { paintOp = {}; }
function endOp() { if (paintOp && Object.keys(paintOp).length) { undoStack.push(paintOp); changed(); } paintOp = null; renderAll(); }
function needActive() { if (!active) { alert('Pick a player (or Not a player) on the left first. Add players with the box under the list.'); return false; } return true; }

function changed() {
  document.getElementById('saveState').textContent = 'Saving…';
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 400);
}
async function save() {
  const el = document.getElementById('saveState');
  try {
    const res = await api('/api/labels', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({roster: labels.roster, crops: labels.crops})});
    el.className = ''; el.textContent = `Saved ${new Date(res.updated_at_utc).toLocaleTimeString()}`;
    renderProgress(res.progress);
  } catch (err) { el.className = 'err'; el.textContent = `NOT SAVED: ${err.message}`; }
}

const grid = document.getElementById('grid');
grid.addEventListener('contextmenu', e => {
  const t = e.target.closest('.tile'); if (!t) return; e.preventDefault();
  beginOp(); setLabel(t.dataset.crop, null); endOp();
});
grid.addEventListener('mousedown', e => {
  const t = e.target.closest('.tile'); if (!t || e.button !== 0) return;
  if (e.shiftKey) { showContext(t.dataset.crop); return; }
  if (!needActive()) return;
  painting = true; beginOp(); setLabel(t.dataset.crop, active); paintTile(t);
});
grid.addEventListener('mouseover', e => {
  if (!painting) return; const t = e.target.closest('.tile'); if (!t) return;
  setLabel(t.dataset.crop, active); paintTile(t);
});
window.addEventListener('mouseup', () => { if (painting) { painting = false; endOp(); } });
function paintTile(t) { const tag = t.querySelector('.tag'); tag.textContent = labelName(active); tag.style.background = labelColor(active); }

function fillGroup() {
  if (!needActive()) return;
  beginOp(); for (const id of S.groups[groupIdx].crop_ids) if (!labels.crops[id]) setLabel(id, active); endOp();
}
function undo() {
  const op = undoStack.pop(); if (!op) return;
  for (const [id, prev] of Object.entries(op)) { if (prev) labels.crops[id] = prev; else delete labels.crops[id]; }
  changed(); renderAll();
}
function step(d) { groupIdx = Math.max(0, Math.min(S.groups.length - 1, groupIdx + d)); renderAll(); document.querySelector('section').scrollTop = 0; }
function nextTodo() {
  for (let k = 1; k <= S.groups.length; k++) { const i = (groupIdx + k) % S.groups.length; if (!groupDone(S.groups[i])) { groupIdx = i; break; } }
  renderAll(); document.querySelector('section').scrollTop = 0;
}

document.getElementById('addBtn').onclick = () => {
  const name = document.getElementById('newName').value.trim();
  if (!name) return;
  const nums = labels.roster.map(p => parseInt(p.id.slice(1), 10));
  const id = 'p' + String((nums.length ? Math.max(...nums) : 0) + 1).padStart(2, '0');
  labels.roster.push({id, name, team: document.getElementById('newTeam').value, note: ''});
  active = id; document.getElementById('newName').value = '';
  changed(); renderAll();
};
document.getElementById('newName').addEventListener('keydown', e => { if (e.key === 'Enter') document.getElementById('addBtn').click(); });
document.getElementById('fillBtn').onclick = fillGroup;
document.getElementById('onlyTodo').onchange = renderGroup;
document.getElementById('tileSize').oninput = e => document.documentElement.style.setProperty('--tile-h', `${e.target.value}px`);
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (document.getElementById('modal').style.display === 'flex') { if (e.key === 'Escape') hideContext(); return; }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (/^[0-9]$/.test(k)) { const i = (parseInt(k, 10) + 9) % 10; if (labels.roster[i]) { active = labels.roster[i].id; renderRoster(); renderSpecials(); } return; }
  if (SPECIAL_KEYS[k]) { active = SPECIAL_KEYS[k]; renderRoster(); renderSpecials(); return; }
  if (k === 'f') fillGroup();
  if (k === 'n') step(1);
  if (k === 'p') step(-1);
  if (k === 'j') nextTodo();
});

function showContext(id) {
  const crop = cropById[id];
  const frame = S.frames.find(f => f.side === crop.side && f.frame_index === crop.frame_index);
  const img = new Image();
  img.onload = () => {
    const cv = document.getElementById('ctxCanvas'); cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const ctx = cv.getContext('2d'); ctx.drawImage(img, 0, 0);
    const sc = frame.image_scale;
    for (const c of S.crops) {
      if (c.side !== crop.side || c.frame_index !== crop.frame_index) continue;
      const [x1, y1, x2, y2] = c.bbox_xyxy.map(v => v * sc); const l = labels.crops[c.crop_id];
      const mine = c.crop_id === id;
      ctx.lineWidth = mine ? 4 : 2;
      ctx.strokeStyle = mine ? '#f0b429' : (l ? labelColor(l) : 'rgba(255,255,255,.55)');
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      if (l || mine) { ctx.font = '14px sans-serif'; ctx.fillStyle = mine ? '#f0b429' : '#fff'; ctx.fillText(labelName(l) || '?', x1, Math.max(14, y1 - 4)); }
    }
    document.getElementById('ctxCap').textContent = `${crop.side} camera · ${fmtTime(crop.time_s)} · frame ${crop.frame_index} · Esc or click to close`;
    document.getElementById('modal').style.display = 'flex';
  };
  img.src = `/files/${frame.image}`;
}
function hideContext() { document.getElementById('modal').style.display = 'none'; }
document.getElementById('modal').onclick = hideContext;
window.addEventListener('beforeunload', e => { if (document.getElementById('saveState').textContent.startsWith('Saving')) { e.preventDefault(); e.returnValue = ''; } });

(async () => {
  try {
    S = await api('/api/state');
    labels = S.labels; labels.crops = labels.crops || {};
    for (const c of S.crops) cropById[c.crop_id] = c;
    const first = S.groups.findIndex(g => !groupDone(g)); groupIdx = first < 0 ? 0 : first;
    renderAll(); renderProgress(S.progress);
    document.getElementById('saveState').textContent = labels.updated_at_utc ? `Last saved ${new Date(labels.updated_at_utc).toLocaleString()}` : 'Nothing saved yet';
  } catch (err) { document.getElementById('saveState').textContent = `Could not load: ${err.message}`; }
})();
</script>
</body>
</html>
"""


def make_handler(store: PlayerIdentityLabelStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            if not self.path.startswith("/files/"):
                print(f"{self.address_string()} - {fmt % args}")

        def _send(self, body: bytes, content_type: str, status: int = 200, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            self._send(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/":
                    self._send(HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif parsed.path == "/api/state":
                    self._send_json(store.state())
                elif parsed.path.startswith("/files/"):
                    path = store.file_path(unquote(parsed.path[len("/files/") :]))
                    self._send(path.read_bytes(), "image/jpeg", cache=True)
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
    parser = argparse.ArgumentParser(description="Serve the player identity labelling page.")
    parser.add_argument("--pack-dir", type=Path, required=True, help="Folder with pack.json.")
    parser.add_argument("--labels-json", type=Path, default=None, help="Defaults to <pack-dir>/labels.json.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    store = PlayerIdentityLabelStore(args.pack_dir, args.labels_json)
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(store))
    print("== Player Identity Labeller ==")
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
