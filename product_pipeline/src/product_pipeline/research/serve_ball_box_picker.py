"""Box the ball in one key: pick which of the detector's boxes is the ball, or click it.

For each listed frame (``--focus-json``) the page shows every box any source found there, zoomed and
numbered: the labelling pack's prediction, V2's run of record (all its rows, confirmed or not) and V3's
Stage 1 candidates (every detector hit in the frame). All are drawn alike and ordered left to right, with no
source named, so a label never leans towards one tracker. Press the number of the box that is the ball;
if none is, click the ball in the frame, then click its centre in the zoom. O / X mark the ball occluded /
out of frame after all; U skips; Z undoes the last save. Saves go through ``BallTrackV2GtLabelStore``, into
the same GT files and format as ``serve_ball_track_v2_gt_labeler``.

``--review-log`` is review mode, for frames that already carry a label (e.g. "occluded" frames checked
for a ball held in a player's hands): a frame counts as done once it has been looked at in this mode, and
the log (one JSON line per decision, undos included) keeps that across restarts.

    python -m product_pipeline.research.serve_ball_box_picker \\
        --manifest-json data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json \\
        --focus-json .worktrees/ball-v3/evidence/benchmarks/ball-proposer-2026-11/label_focus_visible_unboxed.json \\
        --candidates-root output/ball_v3_2026_12/candidates_v1 \\
        --v2-run-root output/ball_proposer_2026_11/ab_v2/baseline --port 8799
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

from .serve_ball_track_v2_gt_labeler import BallTrackV2GtLabelStore

MAX_OPTIONS = 9


def merge_options(boxes: Sequence[Sequence[float]], max_options: int = MAX_OPTIONS) -> List[List[float]]:
    """Boxes (x1, y1, x2, y2) from every source -> one per object: a box whose centre is within half a width
    (at least 4 px) of a kept one is the same object. Ordered left to right, then top to bottom, so the
    order says nothing about the source. At most ``max_options`` (the largest-scored sources come first in
    ``boxes``, so the cut keeps them)."""
    kept: List[List[float]] = []
    for b in boxes:
        x1, y1, x2, y2 = (float(v) for v in b[:4])
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy, w = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
        same = False
        for k in kept:
            kx, ky, kw = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2, max(k[2] - k[0], k[3] - k[1])
            if ((cx - kx) ** 2 + (cy - ky) ** 2) ** 0.5 <= max(4.0, 0.5 * min(w, kw)):
                same = True
                break
        if not same:
            kept.append([x1, y1, x2, y2])
        if len(kept) >= max_options:
            break
    return sorted(kept, key=lambda k: ((k[0] + k[2]) / 2, (k[1] + k[3]) / 2))


class BoxPicker:
    def __init__(
        self,
        store: BallTrackV2GtLabelStore,
        candidates_root: Optional[Path],
        v2_run_root: Optional[Path],
        review_log: Optional[Path] = None,
    ):
        self.store = store
        self.candidates_root = candidates_root
        self.v2_run_root = v2_run_root
        self._candidates: Dict[str, Dict[int, List[List[float]]]] = {}
        self._v2: Dict[str, Dict[int, List[List[float]]]] = {}
        self.skipped: set = set()
        self.review_log = review_log
        self.reviewed: set = set()
        if review_log is not None and review_log.exists():
            for line in review_log.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                key = (entry["clip"], int(entry["f"]))
                (self.reviewed.discard if entry.get("undo") else self.reviewed.add)(key)

    def _candidate_boxes(self, clip: str) -> Dict[int, List[List[float]]]:
        if clip in self._candidates or self.candidates_root is None:
            return self._candidates.get(clip, {})
        path = self.candidates_root / f"{clip}.json.gz"
        if not path.exists():  # still being made: look again next time
            return {}
        with gzip.open(path, "rt", encoding="utf-8") as f:
            record = json.load(f)
        out: Dict[int, List[List[float]]] = {}
        for fr in record["frames"]:
            rows = sorted(fr.get("c", []), key=lambda c: -float(c[4]))
            out[int(fr["f"])] = [[c[0] - c[2] / 2, c[1] - c[3] / 2, c[0] + c[2] / 2, c[1] + c[3] / 2] for c in rows]
        self._candidates[clip] = out
        return out

    def _v2_boxes(self, clip: str) -> Dict[int, List[List[float]]]:
        if clip in self._v2 or self.v2_run_root is None:
            return self._v2.get(clip, {})
        out: Dict[int, List[List[float]]] = {}
        path = self.v2_run_root / clip / "detections_coco_baseline.json"
        if path.exists():
            coco = json.loads(path.read_text(encoding="utf-8"))
            frame_of = {int(i["id"]): int(i["frame_index"]) for i in coco.get("images", [])}
            for a in sorted(coco.get("annotations", []), key=lambda a: -float(a.get("score", 0.0))):
                x, y, w, h = (float(v) for v in a["bbox"])
                out.setdefault(frame_of.get(int(a["image_id"]), -1), []).append([x, y, x + w, y + h])
        self._v2[clip] = out
        return out

    def clip_ball_width(self, clip: str) -> float:
        widths = [
            max(b[2] - b[0], b[3] - b[1])
            for fr in self.store.clips[clip]["frames_by_index"].values()
            if (b := fr.get("bbox_xyxy"))
        ]
        return float(statistics.median(widths)) if widths else 10.0

    def queue(self) -> Dict[str, Any]:
        rows = []
        for clip_id, clip in self.store.clips.items():
            for fr in clip["frames"]:
                f = int(fr["frame_index"])
                rows.append(
                    {
                        "clip": clip_id,
                        "f": f,
                        "visibility": str(fr.get("visibility", "todo")),
                        "boxed": bool(fr.get("bbox_xyxy")),
                        "skipped": (clip_id, f) in self.skipped,
                    }
                )
        for r in rows:
            if self.review_log is not None:
                r["done"] = (r["clip"], r["f"]) in self.reviewed
            else:
                r["done"] = r["boxed"] or r["visibility"] in ("occluded", "out_of_frame")
        done = sum(1 for r in rows if r["done"])
        return {"frames": rows, "done": done, "total": len(rows)}

    def frame(self, clip: str, f: int) -> Dict[str, Any]:
        data = self.store.frame_data(clip, f)
        boxes = (
            [p["bbox_xyxy"] for p in data.get("predictions", [])]
            + self._v2_boxes(clip).get(f, [])
            + self._candidate_boxes(clip).get(f, [])
        )
        return {
            "clip": clip,
            "f": f,
            "label": data["label"],
            "visibility": data["visibility"],
            "bbox_xyxy": data.get("bbox_xyxy"),
            "options": merge_options(boxes),
            "clip_ball_width": round(self.clip_ball_width(clip), 1),
            "candidates_cached": self.candidates_root is not None and clip in self._candidates,
            "review": self.review_log is not None,
        }

    def save(
        self, clip: str, f: int, action: str, bbox: Optional[List[float]] = None, undo: bool = False
    ) -> Dict[str, Any]:
        if action == "skip":
            self.skipped.add((clip, f))
            return self.frame(clip, f)
        self.skipped.discard((clip, f))
        if action == "visible":  # without a box: visible, unboxed (what undo puts back)
            self.store.update_frame(clip_id=clip, frame_index=f, visibility="visible", bbox_xyxy=bbox or None)
        elif action in ("occluded", "out_of_frame"):
            self.store.update_frame(clip_id=clip, frame_index=f, visibility=action)
        else:
            raise ValueError(f"unknown action {action}")
        if self.review_log is not None:
            (self.reviewed.discard if undo else self.reviewed.add)((clip, f))
            entry = {"clip": clip, "f": f, "action": action, "bbox_xyxy": bbox, "undo": undo}
            with self.review_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")
        return self.frame(clip, f)


def make_handler(picker: BoxPicker):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            return

        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, status: int = 200) -> None:
            self._send(json.dumps(obj).encode(), "application/json", status)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self._send(HTML.encode(), "text/html; charset=utf-8")
                elif url.path == "/api/queue":
                    self._json(picker.queue())
                elif url.path == "/api/frame":
                    self._json(picker.frame(q["clip"], int(q["f"])))
                elif url.path == "/api/image":
                    self._send(picker.store.image_bytes(q["clip"], int(q["f"])), "image/jpeg")
                else:
                    self._json({"error": "not found"}, 404)
            except Exception as exc:  # noqa: BLE001 - shown in the page
                self._json({"error": str(exc)}, 400)

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._json(
                    picker.save(
                        body["clip"], int(body["f"]), body["action"], body.get("bbox_xyxy"), bool(body.get("undo"))
                    )
                )
            except Exception as exc:  # noqa: BLE001 - shown in the page
                self._json({"error": str(exc)}, 400)

    return Handler


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Ball box picker</title>
<style>
body{margin:0;font-family:system-ui;background:#111;color:#eee}
#top{padding:8px 12px;background:#1b1b1b;border-bottom:1px solid #333;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
#top b{font-size:15px} .keys{color:#aaa;font-size:13px} .keys kbd{background:#333;border-radius:3px;padding:1px 5px;color:#fff}
#status{margin-left:auto;font-size:13px}
#crops{display:flex;flex-wrap:wrap;gap:8px;padding:10px 12px}
.crop{position:relative;cursor:pointer;border:2px solid #333;border-radius:6px;overflow:hidden}
.crop:hover{border-color:#fc0} .crop.chosen{border-color:#3d3}
.crop span{position:absolute;left:4px;top:2px;font:bold 20px system-ui;color:#fc0;text-shadow:0 0 3px #000}
#none{color:#aaa;font-size:14px;padding:10px 12px}
#wrap{position:relative;padding:0 12px 12px}
#frame{width:100%;display:block;cursor:crosshair}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;flex-direction:column;gap:8px}
#zoom canvas{cursor:crosshair;border:1px solid #555}
#msg{color:#f66}
</style></head><body>
<div id="top"><b id="where">loading</b>
<span class="keys"><kbd>1</kbd>-<kbd>9</kbd> that box is the ball &middot; none? <b>click the ball</b> in the frame &middot;
<kbd>O</kbd> occluded &middot; <kbd>X</kbd> out of frame &middot; <kbd>U</kbd> skip &middot; <kbd>Z</kbd> undo last &middot; <kbd>&larr;</kbd><kbd>&rarr;</kbd> move</span>
<span id="status"></span></div>
<div id="review" style="display:none;padding:8px 12px;background:#2a2410;color:#fc0;font-size:15px">Labelled <b>occluded</b>. Is the ball <b>held in a player's hands</b>? Press its number, or click it. If not, press the letter <kbd>O</kbd> (oh) to keep it occluded.</div>
<div id="crops"></div><div id="none"></div>
<div id="wrap"><canvas id="frame"></canvas></div>
<div id="zoom"><div>Click the centre of the ball. <kbd>Esc</kbd> cancels.</div><canvas id="zc" width="600" height="600"></canvas></div>
<div id="msg"></div>
<script>
let Q=[],i=0,F=null,img=new Image(),zoomAt=null,undo=[];const ZR=100,ZS=3,CR=40,CS=3;
const $=id=>document.getElementById(id);
async function api(u,o){const r=await fetch(u,o);const j=await r.json();if(j.error)throw new Error(j.error);return j}
function isDone(r){return r.done}
async function loadQueue(){const q=await api("/api/queue");Q=q.frames;$("status").textContent=q.done+" / "+q.total+" done";return q}
function nextOpen(from){for(let k=from;k<Q.length;k++)if(!isDone(Q[k])&&!Q[k].skipped)return k;for(let k=0;k<Q.length;k++)if(!isDone(Q[k])&&!Q[k].skipped)return k;return Math.min(from,Q.length-1)}
async function show(k){i=Math.max(0,Math.min(Q.length-1,k));const r=Q[i];$("msg").textContent="";
 F=await api(`/api/frame?clip=${r.clip}&f=${r.f}`);
 $("where").textContent=`${F.label} · frame ${F.f} · ${i+1}/${Q.length}`+(F.bbox_xyxy?" · boxed":"")+(F.candidates_cached?"":" · (V3 candidates not cached yet)");
 $("review").style.display=F.review?"block":"none";
 await new Promise(res=>{img.onload=res;img.src=`/api/image?clip=${r.clip}&f=${r.f}&t=${Date.now()}`});draw()}
function centre(b){return[(b[0]+b[2])/2,(b[1]+b[3])/2]}
function draw(){const c=$("frame"),x=c.getContext("2d");c.width=img.width;c.height=img.height;x.drawImage(img,0,0);
 x.lineWidth=2;x.font="bold 28px system-ui";
 F.options.forEach((b,n)=>{x.strokeStyle="#fc0";x.strokeRect(b[0]-3,b[1]-3,b[2]-b[0]+6,b[3]-b[1]+6);x.fillStyle="#fc0";x.fillText(n+1,b[2]+5,b[1]-2)});
 if(F.bbox_xyxy){const b=F.bbox_xyxy;x.strokeStyle="#3d3";x.lineWidth=3;x.strokeRect(b[0]-5,b[1]-5,b[2]-b[0]+10,b[3]-b[1]+10)}
 const cr=$("crops");cr.innerHTML="";
 F.options.forEach((b,n)=>{const d=document.createElement("div");d.className="crop";const cv=document.createElement("canvas");cv.width=2*CR*CS;cv.height=2*CR*CS;
  const [cx,cy]=centre(b),g=cv.getContext("2d");g.imageSmoothingEnabled=false;g.drawImage(img,cx-CR,cy-CR,2*CR,2*CR,0,0,2*CR*CS,2*CR*CS);
  g.strokeStyle="#fc0";g.lineWidth=1;g.strokeRect((b[0]-cx+CR-2)*CS,(b[1]-cy+CR-2)*CS,(b[2]-b[0]+4)*CS,(b[3]-b[1]+4)*CS);
  if(F.bbox_xyxy){const [gx,gy]=centre(F.bbox_xyxy);if(Math.hypot(gx-cx,gy-cy)<3)d.classList.add("chosen")}
  const s=document.createElement("span");s.textContent=n+1;d.append(cv,s);d.onclick=()=>pick(n);cr.append(d)});
 $("none").textContent=F.options.length?"":"No detector box in this frame: click the ball in the frame below (or O / X / U)."}
async function post(clip,f,action,bbox,undo){await api("/api/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({clip,f,action,bbox_xyxy:bbox,undo:!!undo})})}
async function save(action,bbox){const r=Q[i];
 if(action!=="skip")undo.push({k:i,clip:r.clip,f:r.f,visibility:F.visibility,bbox:F.bbox_xyxy});
 try{await post(r.clip,r.f,action,bbox)}catch(e){$("msg").textContent=e.message;return}
 await loadQueue();await show(nextOpen(i+1))}
async function undoLast(){const u=undo.pop();if(!u){$("msg").textContent="nothing to undo";return}
 try{await post(u.clip,u.f,u.visibility==="visible"||u.visibility==="todo"?"visible":u.visibility,u.bbox,true)}catch(e){$("msg").textContent=e.message;return}
 await loadQueue();await show(u.k)}
function pick(n){if(n<F.options.length)save("visible",F.options[n])}
$("frame").onclick=e=>{const c=$("frame"),r=c.getBoundingClientRect();zoomAt=[(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height];
 const z=$("zc"),g=z.getContext("2d");g.imageSmoothingEnabled=false;g.fillStyle="#000";g.fillRect(0,0,600,600);g.drawImage(img,zoomAt[0]-ZR,zoomAt[1]-ZR,2*ZR,2*ZR,0,0,600,600);$("zoom").style.display="flex"};
$("zc").onclick=e=>{const r=$("zc").getBoundingClientRect();const x=zoomAt[0]-ZR+(e.clientX-r.left)/ZS,y=zoomAt[1]-ZR+(e.clientY-r.top)/ZS;
 // size: the nearest detector box if it is on this ball, else the clip's usual ball width
 let w=F.clip_ball_width,best=1e9;F.options.forEach(b=>{const [cx,cy]=centre(b),d=Math.hypot(cx-x,cy-y);if(d<best&&d<Math.max(6,b[2]-b[0])){best=d;w=Math.max(b[2]-b[0],b[3]-b[1])}});
 $("zoom").style.display="none";save("visible",[x-w/2,y-w/2,x+w/2,y+w/2])};
document.onkeydown=e=>{if($("zoom").style.display==="flex"){if(e.key==="Escape")$("zoom").style.display="none";return}
 if(e.key>="1"&&e.key<="9")pick(+e.key-1);else if(e.key==="o"||e.key==="O")save("occluded");else if(e.key==="x"||e.key==="X")save("out_of_frame");
 else if(e.key==="u"||e.key==="U")save("skip");else if(e.key==="ArrowRight")show(i+1);else if(e.key==="ArrowLeft")show(i-1);else if(e.key==="z"||e.key==="Z")undoLast()};
(async()=>{await loadQueue();await show(nextOpen(0))})();
</script></body></html>"""


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest-json", type=Path, required=True)
    p.add_argument("--focus-json", type=Path, default=None)
    p.add_argument("--candidates-root", type=Path, default=None, help="V3 Stage 1 cache (<clip>.json.gz)")
    p.add_argument(
        "--v2-run-root", type=Path, default=None, help="V2 run folder (<clip>/detections_coco_baseline.json)"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8799)
    p.add_argument("--review-log", type=Path, default=None, help="review mode: decisions log (JSON lines)")
    args = p.parse_args(argv)
    picker = BoxPicker(
        BallTrackV2GtLabelStore(args.manifest_json, focus_json=args.focus_json),
        args.candidates_root,
        args.v2_run_root,
        review_log=args.review_log,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(picker))
    print(f"Ball box picker: {picker.queue()['total']} frames. Open http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
