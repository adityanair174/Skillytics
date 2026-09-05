"""Local click-to-label web tool for the ball GT false-positive review pack.

Shows each flagged frame (rendered annotated image + zoom crop) one at a time.
You click one button per frame:

  * Visible (real ball)  -> flips the GT label for that frame to "visible"
                            (with a per-clip backup), fixing an answer-key error.
  * Not a ball (FP)      -> leaves GT as-is (it was correct) and records the frame
                            + box as a detector HARD-NEGATIVE candidate.
  * Sideline ball        -> real ball but not in play; leaves GT as-is, recorded
                            separately (the tracker should ignore these).
  * Skip                 -> no decision yet.

All verdicts persist to decisions.json so you can stop and resume. The "not a
ball" / "sideline" rows are exactly the hard negatives the detector step needs.

Usage:
    PYTHONPATH=product_pipeline/src .vision/bin/python \
      -m product_pipeline.research.serve_ball_track_v2_fp_review \
      --manifest-json data_output/ball_track_v2_gt/paired_benchmark_v2/fp_review_pack/manifest.json
    # then open http://127.0.0.1:8791
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

VERDICTS = {"visible", "not_ball", "sideline", "skip"}
REPO_ROOT = Path(__file__).resolve().parents[3]


class ReviewStore:
    def __init__(self, manifest_path: Path, gt_dir: Path, decisions_path: Path):
        self.manifest_path = manifest_path
        self.gt_dir = gt_dir
        self.decisions_path = decisions_path
        manifest = json.loads(manifest_path.read_text())
        self.rows: List[Dict[str, Any]] = manifest["rows_sorted_by_score"]
        self.decisions: Dict[str, str] = {}
        if decisions_path.exists():
            self.decisions = json.loads(decisions_path.read_text()).get("decisions", {})
        self._backed_up: set[str] = set()
        self.backup_dir = gt_dir / f"_backup_review_{time.strftime('%Y%m%d_%H%M%S')}"

    @staticmethod
    def key(row: Dict[str, Any]) -> str:
        return f"{row['clip']}:{row['frame_index']}"

    def _persist(self) -> None:
        self.decisions_path.write_text(
            json.dumps(
                {
                    "manifest": str(self.manifest_path),
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "decisions": self.decisions,
                },
                indent=2,
            )
        )

    def _backup_gt(self, clip: str) -> None:
        if clip in self._backed_up:
            return
        self.backup_dir.mkdir(exist_ok=True)
        src = self.gt_dir / f"{clip}.gt.json"
        if src.exists():
            shutil.copy2(src, self.backup_dir / src.name)
        self._backed_up.add(clip)

    def _flip_gt_to_visible(self, clip: str, frame_index: int) -> str:
        gt_path = self.gt_dir / f"{clip}.gt.json"
        data = json.loads(gt_path.read_text())
        for f in data["frames"]:
            if f["frame_index"] == frame_index:
                old = f.get("visibility")
                if old == "visible":
                    return "already_visible"
                self._backup_gt(clip)
                f["visibility"] = "visible"
                f["corrected_from"] = old
                f["correction_note"] = "fp_review tool: user confirmed real ball"
                gt_path.write_text(json.dumps(data, indent=2))
                return f"{old}->visible"
        return "frame_not_found"

    def record(self, index: int, verdict: str) -> Dict[str, Any]:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
        row = self.rows[index]
        gt_result = None
        if verdict == "visible":
            gt_result = self._flip_gt_to_visible(row["clip"], int(row["frame_index"]))
        if verdict == "skip":
            self.decisions.pop(self.key(row), None)
        else:
            self.decisions[self.key(row)] = verdict
        self._persist()
        return {"ok": True, "gt_result": gt_result, "progress": self.progress()}

    def progress(self) -> Dict[str, int]:
        counts = {"visible": 0, "not_ball": 0, "sideline": 0}
        for v in self.decisions.values():
            if v in counts:
                counts[v] += 1
        return {"total": len(self.rows), "decided": len(self.decisions), **counts}

    def state(self) -> Dict[str, Any]:
        rows = []
        for i, r in enumerate(self.rows):
            rows.append(
                {
                    "index": i,
                    "clip": r["clip"],
                    "frame_index": r["frame_index"],
                    "gt_label": r["gt_label"],
                    "det_score": round(float(r["det_score"]), 3),
                    "verdict": self.decisions.get(self.key(r)),
                }
            )
        return {"rows": rows, "progress": self.progress()}


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Ball FP review</title>
<style>
 body{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#111;color:#eee}
 #bar{padding:10px 16px;background:#1b1b1b;border-bottom:1px solid #333;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
 #bar b{color:#fff} .pill{padding:2px 8px;border-radius:10px;font-size:13px}
 .v{background:#1d4d2b;color:#9f9} .n{background:#5a1d1d;color:#f99} .s{background:#5a4a1d;color:#fd9}
 #wrap{padding:16px;text-align:center} img{max-width:100%;border:1px solid #333;border-radius:6px}
 #meta{margin:10px 0;font-size:15px} #meta .lbl{color:#fb6}
 #btns{margin:14px 0;display:flex;gap:12px;justify-content:center;flex-wrap:wrap}
 button{font-size:16px;padding:12px 18px;border:0;border-radius:8px;cursor:pointer;color:#fff}
 .bv{background:#2e8b46} .bn{background:#b3433f} .bs{background:#b3923f} .bk{background:#555} .bp{background:#444}
 button:hover{filter:brightness(1.15)} kbd{background:#333;border-radius:4px;padding:1px 6px;font-size:12px}
 #done{display:none;font-size:20px;margin-top:40px}
</style></head><body>
<div id="bar">
 <b>Ball false-positive review</b>
 <span id="prog"></span>
 <span class="pill v">visible <span id="cv">0</span></span>
 <span class="pill n">not-ball <span id="cn">0</span></span>
 <span class="pill s">sideline <span id="cs">0</span></span>
 <span style="margin-left:auto;font-size:12px;color:#888">keys: <kbd>v</kbd> visible · <kbd>n</kbd> not-ball · <kbd>s</kbd> sideline · <kbd>k</kbd> skip · <kbd>&larr;</kbd> back</span>
</div>
<div id="wrap">
 <div id="meta"></div>
 <img id="img" src="">
 <div id="btns">
  <button class="bv" onclick="vote('visible')">✅ Visible — real ball (v)</button>
  <button class="bn" onclick="vote('not_ball')">❌ Not a ball (n)</button>
  <button class="bs" onclick="vote('sideline')">🟡 Sideline ball (s)</button>
  <button class="bk" onclick="vote('skip')">⏭ Skip (k)</button>
  <button class="bp" onclick="back()">◀ Back</button>
 </div>
 <div id="done">🎉 All frames reviewed. You can close this tab. GT fixes were applied live.</div>
</div>
<script>
let rows=[], cur=0;
async function load(){ const s=await (await fetch('/api/state')).json(); rows=s.rows; updateProg(s.progress); cur=firstUndecided(); show(); }
function firstUndecided(){ for(let i=0;i<rows.length;i++) if(!rows[i].verdict) return i; return rows.length; }
function updateProg(p){ document.getElementById('prog').textContent=`${p.decided}/${p.total} decided`;
 document.getElementById('cv').textContent=p.visible; document.getElementById('cn').textContent=p.not_ball; document.getElementById('cs').textContent=p.sideline; }
function show(){
 if(cur>=rows.length){ document.getElementById('img').style.display='none'; document.getElementById('btns').style.display='none'; document.getElementById('meta').textContent=''; document.getElementById('done').style.display='block'; return; }
 const r=rows[cur];
 document.getElementById('meta').innerHTML=`#${cur+1}/${rows.length} &nbsp; <b>${r.clip}</b> frame ${r.frame_index} &nbsp; currently marked <span class="lbl">${r.gt_label}</span> &nbsp; detector score ${r.det_score}` + (r.verdict?` &nbsp; — your call: <b>${r.verdict}</b>`:'');
 document.getElementById('img').src='/image?i='+r.index+'&t='+Date.now();
}
async function vote(v){ const r=rows[cur]; const res=await (await fetch('/api/verdict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:r.index,verdict:v})})).json();
 r.verdict=(v==='skip')?null:v; updateProg(res.progress); cur++; show(); }
function back(){ if(cur>0) cur--; show(); }
document.addEventListener('keydown',e=>{ const k=e.key.toLowerCase();
 if(k==='v')vote('visible'); else if(k==='n')vote('not_ball'); else if(k==='s')vote('sideline'); else if(k==='k')vote('skip'); else if(e.key==='ArrowLeft')back(); });
load();
</script></body></html>"""


def make_handler(store: ReviewStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/state":
                self._send(200, json.dumps(store.state()).encode(), "application/json")
            elif parsed.path == "/image":
                qs = parse_qs(parsed.query)
                try:
                    i = int(qs.get("i", ["-1"])[0])
                    img_path = REPO_ROOT / store.rows[i]["image"]
                    self._send(200, img_path.read_bytes(), "image/jpeg")
                except Exception:
                    self._send(404, b"not found", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/verdict":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            try:
                result = store.record(int(payload["index"]), str(payload["verdict"]))
                self._send(200, json.dumps(result).encode(), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"ok": False, "error": str(exc)}).encode(), "application/json")

    return Handler


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Serve the ball FP-review click-to-label tool.")
    p.add_argument(
        "--manifest-json",
        type=Path,
        required=True,
        help="fp_review_pack/manifest.json from export_ball_track_v2_gt_fp_review_pack.",
    )
    p.add_argument("--gt-dir", type=Path, default=None, help="GT labels dir (default: <manifest>/../../gt_labels).")
    p.add_argument(
        "--decisions-json", type=Path, default=None, help="Where to persist verdicts (default: alongside manifest)."
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = args.manifest_json.resolve()
    gt_dir = (args.gt_dir or manifest.parent.parent / "gt_labels").resolve()
    decisions = (args.decisions_json or manifest.parent / "decisions.json").resolve()
    store = ReviewStore(manifest, gt_dir, decisions)
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(store))
    p = store.progress()
    print(f"Ball FP review: {p['total']} frames ({p['decided']} already decided).")
    print(f"GT dir: {gt_dir}")
    print(f"Decisions: {decisions}")
    print(f"Open http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
