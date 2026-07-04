"""Serve a local web helper for BallTrackV2 frame-level GT labels.

This edits the GT JSON files produced by bootstrap_ball_track_v2_gt_pack directly:

    python -m product_pipeline.serve_ball_track_v2_gt_labeler \
      --manifest-json data_output/ball_track_v2_gt/highres_smoke_2026_06_28/manifest.json

Then open http://127.0.0.1:8790 .
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2


SUPPORTED_VISIBILITY = {"todo", "visible", "occluded", "out_of_frame"}


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_bbox(value: Any) -> Optional[List[float]]:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("bbox_xyxy must be a 4-value list")
    x1, y1, x2, y2 = [float(v) for v in value]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must have positive width and height")
    return [x1, y1, x2, y2]


class BallTrackV2GtLabelStore:
    def __init__(self, manifest_json: Path, focus_json: Optional[Path] = None) -> None:
        self.manifest_json = manifest_json
        self.manifest = _load_json(manifest_json)
        self.clips: Dict[str, Dict[str, Any]] = {}
        self.predictions: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        # Optional focus list {clip_id: [frame_index, ...]}: restricts the
        # frames listed in the UI (labels still write to the full GT json).
        self.focus: Dict[str, set] = {}
        if focus_json is not None:
            self.focus = {
                clip: {int(f) for f in frames}
                for clip, frames in _load_json(focus_json).items()
            }
        self._load_clips()

    def _load_clips(self) -> None:
        clips = self.manifest.get("clips", [])
        if not isinstance(clips, list):
            raise ValueError(f"Manifest must contain a clips list: {self.manifest_json}")
        for clip in clips:
            clip_id = str(clip.get("clip_id", "")).strip()
            if not clip_id:
                raise ValueError(f"Clip missing clip_id in {self.manifest_json}")
            gt_json = Path(str(clip.get("gt_json", "")))
            gt_payload = _load_json(gt_json)
            frames = gt_payload.get("frames", [])
            if not isinstance(frames, list):
                raise ValueError(f"GT JSON must contain frames list: {gt_json}")
            frames_by_index = {_safe_int(frame.get("frame_index"), -1): frame for frame in frames}
            if -1 in frames_by_index:
                raise ValueError(f"GT frame missing frame_index in {gt_json}")
            listed_frames = sorted(frames, key=lambda row: _safe_int(row.get("frame_index"), 0))
            if self.focus:
                wanted = self.focus.get(clip_id, set())
                listed_frames = [
                    f for f in listed_frames if _safe_int(f.get("frame_index"), -1) in wanted
                ]
            self.clips[clip_id] = {
                "clip_id": clip_id,
                "label": str(clip.get("label", clip_id)),
                "camera": str(clip.get("camera", "unknown")),
                "scenario": str(clip.get("scenario", "unknown")),
                "gt_json": gt_json,
                "gt_payload": gt_payload,
                "video": Path(str(gt_payload.get("video", clip.get("input_video", "")))),
                "frames": listed_frames,
                "frames_by_index": frames_by_index,
                "coco_json": Path(str(clip.get("coco_json", ""))),
            }
            self._load_predictions(clip_id)

    def _load_predictions(self, clip_id: str) -> None:
        clip = self.clips[clip_id]
        coco_json = clip["coco_json"]
        if not coco_json.exists():
            return
        coco = _load_json(coco_json)
        image_to_frame = {
            _safe_int(image.get("id"), -1): _safe_int(image.get("frame_index"), -1)
            for image in coco.get("images", [])
        }
        for ann in coco.get("annotations", []):
            image_id = _safe_int(ann.get("image_id"), -1)
            frame_index = image_to_frame.get(image_id, -1)
            if frame_index < 0:
                continue
            bbox_xywh = ann.get("bbox")
            if not isinstance(bbox_xywh, list) or len(bbox_xywh) != 4:
                continue
            x, y, w, h = [float(v) for v in bbox_xywh]
            self.predictions.setdefault((clip_id, frame_index), []).append(
                {
                    "bbox_xyxy": [x, y, x + w, y + h],
                    "score": float(ann.get("score", 0.0)),
                    "source": str(ann.get("source", "")),
                    "mode": str(ann.get("mode", "")),
                    "track_id": int(ann.get("track_id", 0)),
                }
            )

    def state(self) -> Dict[str, Any]:
        out_clips: List[Dict[str, Any]] = []
        total = labeled = todo = 0
        for clip in self.clips.values():
            frame_rows = []
            for frame in clip["frames"]:
                frame_index = _safe_int(frame.get("frame_index"), 0)
                visibility = str(frame.get("visibility", "todo"))
                total += 1
                if visibility == "todo":
                    todo += 1
                else:
                    labeled += 1
                frame_rows.append(
                    {
                        "frame_index": frame_index,
                        "visibility": visibility,
                        "has_bbox": bool(frame.get("bbox_xyxy")),
                        "notes": str(frame.get("notes", "")),
                        "prediction_count": len(self.predictions.get((clip["clip_id"], frame_index), [])),
                    }
                )
            out_clips.append(
                {
                    "clip_id": clip["clip_id"],
                    "label": clip["label"],
                    "camera": clip["camera"],
                    "scenario": clip["scenario"],
                    "frames": frame_rows,
                }
            )
        return {
            "manifest_json": str(self.manifest_json),
            "clips": out_clips,
            "progress": {"total": total, "labeled": labeled, "todo": todo},
        }

    def frame_data(self, clip_id: str, frame_index: int) -> Dict[str, Any]:
        clip = self.clips[clip_id]
        frame = clip["frames_by_index"][int(frame_index)]
        return {
            "clip_id": clip_id,
            "label": clip["label"],
            "frame_index": int(frame_index),
            "visibility": str(frame.get("visibility", "todo")),
            "bbox_xyxy": frame.get("bbox_xyxy"),
            "notes": str(frame.get("notes", "")),
            "predictions": self.predictions.get((clip_id, int(frame_index)), []),
        }

    def image_bytes(self, clip_id: str, frame_index: int) -> bytes:
        video = self.clips[clip_id]["video"]
        if not video.exists():
            raise FileNotFoundError(f"Video not found for {clip_id}: {video}")
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"Could not open video: {video}")
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index)):
                raise ValueError(f"Could not seek frame {frame_index} in {video}")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"Could not read frame {frame_index} in {video}")
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise ValueError(f"Could not encode frame {frame_index} in {video}")
            return encoded.tobytes()
        finally:
            cap.release()

    def update_frame(
        self,
        *,
        clip_id: str,
        frame_index: int,
        visibility: str,
        bbox_xyxy: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        visibility = str(visibility).strip().lower()
        if visibility not in SUPPORTED_VISIBILITY:
            raise ValueError(f"visibility must be one of {sorted(SUPPORTED_VISIBILITY)}")
        bbox = _normalize_bbox(bbox_xyxy) if bbox_xyxy is not None else None
        if visibility != "visible":
            bbox = None

        clip = self.clips[clip_id]
        frame = clip["frames_by_index"][int(frame_index)]
        frame["visibility"] = visibility
        if bbox is None:
            frame.pop("bbox_xyxy", None)
        else:
            frame["bbox_xyxy"] = bbox
        self._write_gt(clip)
        return self.frame_data(clip_id, frame_index)

    def _write_gt(self, clip: Dict[str, Any]) -> None:
        gt_json = clip["gt_json"]
        backup = gt_json.with_suffix(gt_json.suffix + ".bak")
        if gt_json.exists() and not backup.exists():
            backup.write_text(gt_json.read_text(encoding="utf-8"), encoding="utf-8")
        gt_json.write_text(json.dumps(clip["gt_payload"], indent=2), encoding="utf-8")


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>BallTrackV2 GT Labeler</title>
<style>
body{font-family:system-ui;margin:0;height:100vh;display:flex;background:#111;color:#eee}
#side{width:340px;overflow:auto;border-right:1px solid #333;padding:10px;background:#181818}
#main{flex:1;display:flex;flex-direction:column;min-width:0}
#toolbar{display:flex;gap:8px;align-items:center;padding:10px;border-bottom:1px solid #333;flex-wrap:wrap}
button{border:1px solid #555;background:#252525;color:#eee;padding:8px 11px;border-radius:6px;cursor:pointer}
button:hover{background:#333}.primary{background:#0b5;border-color:#0b5;color:#041}.danger{background:#702;border-color:#a24}
.clip{font-weight:700;margin:12px 0 4px}.row{padding:4px 6px;border-radius:5px;cursor:pointer;font-size:13px}
.row:hover{background:#282828}.row.active{outline:1px solid #888}.visible{color:#65d46e}.occluded{color:#e6c45b}.out_of_frame{color:#aaa}.todo{color:#ff7777}
#canvasWrap{flex:1;overflow:auto;display:flex;align-items:flex-start;justify-content:center;padding:12px}
#canvas{max-width:none;background:#000;cursor:crosshair}
#status{font-size:13px;color:#ccc}.hint{font-size:12px;color:#aaa}
</style></head><body>
<div id="side"><div id="progress"></div><div id="list"></div></div>
<div id="main">
  <div id="toolbar">
    <button onclick="prev()">A Prev</button><button onclick="next()">D Next</button>
    <button class="primary" onclick="saveVisible()">S Visible</button>
    <button onclick="saveSimple('occluded')">O Occluded</button>
    <button onclick="saveSimple('out_of_frame')">X Out</button>
    <button onclick="copyPred()">Copy Pred</button><button onclick="clearBox()">Clear Box</button>
    <span id="status"></span>
  </div>
  <div class="hint" style="padding:6px 12px">Drag a red GT box if useful. Cyan box = tracker prediction. Visibility labels alone are enough for recall/FP.</div>
  <div id="canvasWrap"><canvas id="canvas"></canvas></div>
</div>
<script>
let state=null, flat=[], cur=0, img=new Image(), box=null, preds=[], drawing=false, start=null, scale=1;
const cv=document.getElementById('canvas'), ctx=cv.getContext('2d');
async function api(path,opt){const r=await fetch(path,opt); if(!r.ok){throw new Error(await r.text())} return await r.json();}
async function load(){state=await api('/api/state'); flatten(); renderList(); show(0);}
function flatten(){flat=[]; state.clips.forEach(c=>c.frames.forEach(f=>flat.push({...f,clip_id:c.clip_id,label:c.label}))); }
function renderProgress(){document.getElementById('progress').innerHTML=`<b>${state.progress.labeled}</b> labeled · <span style="color:#ff7777">${state.progress.todo}</span> todo / ${state.progress.total}`;}
function renderList(){renderProgress(); const list=document.getElementById('list'); list.innerHTML=''; let last='';
  flat.forEach((f,i)=>{ if(f.clip_id!==last){last=f.clip_id; const h=document.createElement('div'); h.className='clip'; h.textContent=f.clip_id; list.appendChild(h);}
    const d=document.createElement('div'); d.className=`row ${f.visibility} ${i===cur?'active':''}`;
    d.textContent=`${i===cur?'▶ ':''}f${String(f.frame_index).padStart(6,'0')} ${f.visibility}${f.has_bbox?' +box':''} (${f.prediction_count} pred)`;
    d.onclick=()=>show(i); list.appendChild(d); });}
async function show(i){cur=Math.max(0,Math.min(flat.length-1,i)); const f=flat[cur]; const fd=await api(`/api/frame?clip_id=${encodeURIComponent(f.clip_id)}&frame_index=${f.frame_index}`);
  box=fd.bbox_xyxy; preds=fd.predictions||[]; document.getElementById('status').textContent=`${f.clip_id} frame ${f.frame_index} · ${fd.visibility} · ${fd.notes||''}`;
  img=new Image(); img.onload=()=>{const maxW=Math.max(720, window.innerWidth-390); scale=Math.min(1, maxW/img.naturalWidth);
    cv.width=Math.round(img.naturalWidth*scale); cv.height=Math.round(img.naturalHeight*scale); draw();}; img.src=`/api/image?clip_id=${encodeURIComponent(f.clip_id)}&frame_index=${f.frame_index}&t=${Date.now()}`;
  renderList();}
function sx(v){return v*scale}
function draw(){ctx.clearRect(0,0,cv.width,cv.height); ctx.drawImage(img,0,0,cv.width,cv.height);
  preds.forEach(p=>{const b=p.bbox_xyxy; ctx.strokeStyle='#00d7ff'; ctx.lineWidth=2; ctx.strokeRect(sx(b[0]),sx(b[1]),sx(b[2]-b[0]),sx(b[3]-b[1]));});
  if(box){ctx.strokeStyle='#ff3333'; ctx.lineWidth=3; ctx.strokeRect(sx(box[0]),sx(box[1]),sx(box[2]-box[0]),sx(box[3]-box[1]));}}
cv.onmousedown=e=>{const r=cv.getBoundingClientRect(); start=[(e.clientX-r.left)/scale,(e.clientY-r.top)/scale]; drawing=true;};
cv.onmousemove=e=>{if(!drawing)return; const r=cv.getBoundingClientRect(); const x=(e.clientX-r.left)/scale,y=(e.clientY-r.top)/scale; box=[Math.min(start[0],x),Math.min(start[1],y),Math.max(start[0],x),Math.max(start[1],y)]; draw();};
cv.onmouseup=()=>{drawing=false;};
async function save(visibility,b){const f=flat[cur]; await api('/api/frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({clip_id:f.clip_id,frame_index:f.frame_index,visibility,bbox_xyxy:b||null})}); state=await api('/api/state'); flatten(); next();}
function saveVisible(){save('visible',box);}
function saveSimple(v){save(v,null);}
function copyPred(){if(preds.length){box=preds[0].bbox_xyxy; draw();}}
function clearBox(){box=null; draw();}
function next(){show(cur+1)} function prev(){show(cur-1)}
document.onkeydown=e=>{if(e.key==='s')saveVisible(); else if(e.key==='o')saveSimple('occluded'); else if(e.key==='x')saveSimple('out_of_frame'); else if(e.key==='d')next(); else if(e.key==='a')prev(); else if(e.key==='p')copyPred();};
load();
</script></body></html>"""


def make_handler(store: BallTrackV2GtLabelStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path in {"/", "/index.html"}:
                    body = HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif parsed.path == "/api/state":
                    self._json(store.state())
                elif parsed.path == "/api/frame":
                    q = parse_qs(parsed.query)
                    self._json(store.frame_data(str(q["clip_id"][0]), int(q["frame_index"][0])))
                elif parsed.path == "/api/image":
                    q = parse_qs(parsed.query)
                    data = store.image_bytes(str(q["clip_id"][0]), int(q["frame_index"][0]))
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._json({"error": "not_found"}, status=404)
            except Exception as exc:  # noqa: BLE001 - convert local tool errors to browser-visible JSON.
                self._json({"error": str(exc)}, status=500)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/frame":
                self._json({"error": "not_found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                saved = store.update_frame(
                    clip_id=str(payload["clip_id"]),
                    frame_index=int(payload["frame_index"]),
                    visibility=str(payload.get("visibility", "todo")),
                    bbox_xyxy=payload.get("bbox_xyxy"),
                )
                self._json({"saved": saved})
            except Exception as exc:  # noqa: BLE001 - convert local tool errors to browser-visible JSON.
                self._json({"error": str(exc)}, status=400)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a local BallTrackV2 GT labeling helper.")
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument(
        "--focus-json",
        type=Path,
        default=None,
        help="Optional {clip_id: [frame_index,...]} filter for the frames listed in the UI.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    store = BallTrackV2GtLabelStore(args.manifest_json, focus_json=args.focus_json)
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(store))
    print(f"BallTrackV2 GT labeler: {store.state()['progress']['total']} frames. Open http://{args.host}:{args.port}")
    print(f"Manifest: {args.manifest_json}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping labeler.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
