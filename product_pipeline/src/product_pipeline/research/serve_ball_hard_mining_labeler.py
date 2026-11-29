"""Local web tool to label ball boxes on the hard-mining pack (one box per frame).

Reads a hard_mining_manifest.json (from export_ball_hard_mining_frames or build_crowded_ball_pack),
serves each core_miss frame, and lets you draw one ball box or mark "no ball". Saves to a
ball_labels.json that export_ball_training_coco turns into a detector training set. A frame with a
``hint_px`` (where the ball was last seen) shows a dashed circle there, and ``z`` zooms 4x around it.

Run:
    python -m product_pipeline.research.serve_ball_hard_mining_labeler \
        --manifest-json data_output/.../ball_detector_hard_mining_v1/hard_mining_manifest.json
Then open http://127.0.0.1:8788 .
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse


class BallLabelStore:
    def __init__(self, manifest_json: Path, *, labels_json: Optional[Path] = None) -> None:
        self.manifest_json = manifest_json
        manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
        # Only core_miss frames need a ball box.
        self.frames: List[Dict[str, Any]] = [
            {
                "clip_id": str(row["clip_id"]),
                "frame_index": int(row["frame_index"]),
                "image_path": str(row["image_path"]),
                "key": f"{row['clip_id']}/{int(row['frame_index'])}",
                "hint_px": row.get("hint_px"),
            }
            for row in manifest.get("frames", [])
            if str(row.get("mining_role")) == "core_miss"
        ]
        self.labels_json = labels_json or manifest_json.with_name("ball_labels.json")
        self.labels: Dict[str, Dict[str, Any]] = {}
        if self.labels_json.exists():
            payload = json.loads(self.labels_json.read_text(encoding="utf-8"))
            self.labels = {str(k): v for k, v in payload.get("labels", {}).items()}

    def state(self) -> Dict[str, Any]:
        frames = []
        for index, frame in enumerate(self.frames):
            label = self.labels.get(frame["key"], {})
            frames.append(
                {
                    "index": index,
                    "clip_id": frame["clip_id"],
                    "frame_index": frame["frame_index"],
                    "status": str(label.get("status", "todo")),
                    "bbox_xyxy": label.get("bbox_xyxy"),
                    "hint_px": frame["hint_px"],
                }
            )
        labeled = sum(1 for f in frames if f["status"] == "labeled")
        no_ball = sum(1 for f in frames if f["status"] == "no_ball")
        return {
            "frames": frames,
            "progress": {
                "total": len(frames),
                "labeled": labeled,
                "no_ball": no_ball,
                "todo": len(frames) - labeled - no_ball,
            },
        }

    def image_bytes(self, index: int) -> bytes:
        path = Path(self.frames[int(index)]["image_path"])
        return path.read_bytes()

    def save_label(self, index: int, *, bbox_xyxy: Optional[List[float]], status: str) -> Dict[str, Any]:
        if status not in {"labeled", "no_ball", "todo"}:
            raise ValueError(f"Invalid status {status!r}")
        if status == "labeled":
            if not bbox_xyxy or len(bbox_xyxy) != 4:
                raise ValueError("labeled status requires a 4-value bbox_xyxy")
            x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
            if x2 <= x1 or y2 <= y1:
                raise ValueError("bbox must have positive width and height")
            bbox_xyxy = [x1, y1, x2, y2]
        else:
            bbox_xyxy = None
        frame = self.frames[int(index)]
        self.labels[frame["key"]] = {
            "clip_id": frame["clip_id"],
            "frame_index": frame["frame_index"],
            "image_path": frame["image_path"],
            "bbox_xyxy": bbox_xyxy,
            "status": status,
        }
        self._write()
        return self.labels[frame["key"]]

    def _write(self) -> None:
        if self.labels_json.exists():
            backup = self.labels_json.with_suffix(self.labels_json.suffix + ".bak")
            if not backup.exists():
                backup.write_text(self.labels_json.read_text(encoding="utf-8"), encoding="utf-8")
        self.labels_json.write_text(
            json.dumps({"manifest_json": str(self.manifest_json), "labels": self.labels}, indent=2),
            encoding="utf-8",
        )


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Ball Labeler</title>
<style>
body{font-family:system-ui;margin:0;display:flex;height:100vh}
#side{width:240px;overflow:auto;border-right:1px solid #ccc;padding:8px;font-size:13px}
#main{flex:1;display:flex;flex-direction:column;align-items:center;padding:8px}
#wrap{position:relative}#canvas{border:1px solid #888;cursor:crosshair;max-width:95vw;max-height:80vh}
button{margin:4px;padding:8px 12px;font-size:14px}
.row{padding:2px 4px;cursor:pointer;border-radius:4px}.row:hover{background:#eee}
.labeled{color:#0a0}.no_ball{color:#999}.todo{color:#c00}
#bar{margin:6px;font-weight:bold}
@media (max-width:900px){body{flex-direction:column;height:auto}#side{width:auto;max-height:22vh;border-right:0;border-bottom:1px solid #ccc}}
</style></head><body>
<div id="side"><div id="prog"></div><div id="list"></div></div>
<div id="main">
  <div id="bar"></div>
  <div id="wrap"><canvas id="canvas"></canvas></div>
  <div>
    <button onclick="prev()">&larr; Prev (a)</button>
    <button onclick="saveBox()">Save box &amp; Next (s)</button>
    <button onclick="noBall()">No ball (n)</button>
    <button onclick="next()">Next &rarr; (d)</button>
    <button onclick="clearBox()">Clear box (c)</button>
  </div>
  <div style="color:#666;font-size:12px">Drag on the image to draw a tight box around the ball. Dashed circle = where the ball was last seen; z = zoom 4x around it.</div>
</div>
<script>
let frames=[],cur=0,img=new Image(),box=null,drawing=false,start=null,scale=1,zoom=false,view=[0,0,1,1];
// view = the part of the image on the canvas (x0, y0, w, h in image px): all of it, or 1/4 around the hint with z.
function setView(){const h=frames[cur].hint_px;
  if(zoom&&h){const w=img.width/4,hh=img.height/4;view=[Math.max(0,Math.min(img.width-w,h[0]-w/2)),Math.max(0,Math.min(img.height-hh,h[1]-hh/2)),w,hh];}
  else view=[0,0,img.width,img.height];}
function toImg(e){const r=cv.getBoundingClientRect();return [view[0]+(e.clientX-r.left)*view[2]/r.width,view[1]+(e.clientY-r.top)*view[3]/r.height];}
const cv=document.getElementById('canvas'),ctx=cv.getContext('2d');
async function api(p,opt){const r=await fetch(p,opt);return await r.json();}
async function load(){const s=await api('/api/state');frames=s.frames;renderProg(s.progress);renderList();show(cur);}
function renderProg(p){document.getElementById('prog').innerHTML=
  `<b>${p.labeled}</b> labeled · ${p.no_ball} no-ball · <span style="color:#c00">${p.todo} todo</span> / ${p.total}`;}
function renderList(){const l=document.getElementById('list');l.innerHTML='';
  frames.forEach((f,i)=>{const d=document.createElement('div');d.className='row '+f.status;
    d.textContent=(i===cur?'▶ ':'')+f.clip_id+' f'+f.frame_index+' ['+f.status+']';
    d.onclick=()=>show(i);l.appendChild(d);});}
function show(i){cur=Math.max(0,Math.min(frames.length-1,i));box=frames[cur].bbox_xyxy||null;
  document.getElementById('bar').textContent=`[${cur+1}/${frames.length}] ${frames[cur].clip_id} frame ${frames[cur].frame_index} — ${frames[cur].status}`;
  img=new Image();img.onload=()=>{const maxW=Math.min(1280,document.getElementById('main').clientWidth-16);scale=Math.min(1,maxW/img.width);
    cv.width=img.width*scale;cv.height=img.height*scale;setView();draw();};img.src='/api/image?i='+cur+'&t='+Date.now();renderList();}
function draw(){ctx.clearRect(0,0,cv.width,cv.height);ctx.drawImage(img,view[0],view[1],view[2],view[3],0,0,cv.width,cv.height);
  const k=cv.width/view[2],h=frames[cur].hint_px;
  if(h){ctx.save();ctx.setLineDash([6,4]);ctx.strokeStyle='#0ff';ctx.lineWidth=2;ctx.beginPath();
    ctx.arc((h[0]-view[0])*k,(h[1]-view[1])*k,Math.max(10,25*k),0,2*Math.PI);ctx.stroke();ctx.restore();}
  if(box){ctx.strokeStyle='#f00';ctx.lineWidth=2;ctx.strokeRect((box[0]-view[0])*k,(box[1]-view[1])*k,(box[2]-box[0])*k,(box[3]-box[1])*k);}}
cv.onmousedown=e=>{start=toImg(e);drawing=true;};
cv.onmousemove=e=>{if(!drawing)return;const [x,y]=toImg(e);
  box=[Math.min(start[0],x),Math.min(start[1],y),Math.max(start[0],x),Math.max(start[1],y)];draw();};
cv.onmouseup=()=>{drawing=false;};
function clearBox(){box=null;draw();}
async function saveBox(){if(!box||box[2]-box[0]<2||box[3]-box[1]<2){alert('Draw a box first');return;}
  await api('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({i:cur,bbox_xyxy:box,status:'labeled'})});frames[cur].status='labeled';frames[cur].bbox_xyxy=box;
  const s=await api('/api/state');renderProg(s.progress);next();}
async function noBall(){await api('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({i:cur,status:'no_ball'})});frames[cur].status='no_ball';frames[cur].bbox_xyxy=null;
  const s=await api('/api/state');renderProg(s.progress);next();}
function next(){show(cur+1);}function prev(){show(cur-1);}
document.onkeydown=e=>{if(e.key==='s')saveBox();else if(e.key==='n')noBall();else if(e.key==='d')next();
  else if(e.key==='a')prev();else if(e.key==='c')clearBox();
  else if(e.key==='z'){zoom=!zoom;setView();draw();}};
load();
</script></body></html>"""


def make_handler(store: BallLabelStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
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
            if parsed.path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/state":
                self._json(store.state())
            elif parsed.path == "/api/image":
                index = int(parse_qs(parsed.query).get("i", ["0"])[0])
                data = store.image_bytes(index)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._json({"error": "not_found"}, status=404)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/label":
                self._json({"error": "not_found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            try:
                saved = store.save_label(
                    int(payload["i"]),
                    bbox_xyxy=payload.get("bbox_xyxy"),
                    status=str(payload.get("status", "labeled")),
                )
            except (KeyError, ValueError) as exc:
                self._json({"error": str(exc)}, status=400)
                return
            self._json({"saved": saved})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local web labeler for ball hard-mining frames.")
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    store = BallLabelStore(args.manifest_json, labels_json=args.labels_json)
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(store))
    print(f"Ball labeler: {len(store.frames)} frames. Open http://{args.host}:{args.port}")
    print(f"Saving labels to: {store.labels_json}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
