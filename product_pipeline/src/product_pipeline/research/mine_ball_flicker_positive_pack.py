"""Mine flicker-miss frames into candidate POSITIVE training labels.

Diagnosis (2026-07-03, phase2h miss analysis): most detector misses are
"flicker" — a GT-visible frame with no detection, bracketed within ~0.5s by
successful detections of the same moving ball. Confidence dips below
threshold on tiny/far and night balls, then recovers. Because each miss is
bracketed, the ball's position on the missed frame can be interpolated
linearly between the neighboring detections with high reliability.

This miner emits a review pack in the same manifest format as
``export_ball_track_v2_gt_fp_review_pack`` so the existing click tool
(`serve_ball_track_v2_fp_review`) can be reused for human verification:

  * press "v" (visible)  -> the interpolated box IS on the ball: keep as a
                            positive training crop (GT flip is a no-op since
                            these frames are already labeled visible);
  * press "n" (not_ball) -> box is NOT on the ball (bad interpolation): drop.

Rows are sorted by an interpolation-reliability score (tighter bracket =
higher score), so the most trustworthy candidates come first.

Usage:
    PYTHONPATH=product_pipeline/src .vision/bin/python \
      -m product_pipeline.research.mine_ball_flicker_positive_pack \
      --out-dir data_output/ball_track_v2_gt/paired_benchmark_v2/flicker_positive_pack
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from product_pipeline.research.export_ball_track_v2_gt_fp_review_pack import _compose_review_image

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNS = REPO_ROOT / "data_output/ball_track_v2_runs/paired_benchmark_v2_phase2h_fpneg_staticfiltered"
DEFAULT_TAG = "finer_tiling_4x8_phase2h_fpneg"
DEFAULT_GT = REPO_ROOT / "data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"
DEFAULT_VIDEOS = REPO_ROOT / "data/test_videos/paired_benchmark_v2"

MAX_BRACKET_SIDE_FRAMES = 20  # each neighboring detection must be this close


def _best_det_by_frame(coco: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    id2f = {im["id"]: int(im["frame_index"]) for im in coco["images"]}
    best: Dict[int, Dict[str, Any]] = {}
    for ann in coco["annotations"]:
        if ann.get("source") != "detection":
            continue  # interpolate between real detections only, not coasted predictions
        f = id2f[ann["image_id"]]
        if f not in best or ann.get("score", 0) > best[f].get("score", 0):
            best[f] = ann
    return best


def _interp(fb: int, fa: int, f: int, bb: List[float], ba: List[float]) -> List[float]:
    t = (f - fb) / (fa - fb)
    return [bb[i] + t * (ba[i] - bb[i]) for i in range(4)]


def mine(runs_root: Path, tag: str, gt_dir: Path, video_root: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    per_clip: Dict[str, Dict[str, int]] = {}

    for gt_path in sorted(gt_dir.glob("*.gt.json")):
        clip = gt_path.name.replace(".gt.json", "")
        coco_path = runs_root / clip / f"detections_coco_{tag}.json"
        video_path = video_root / f"{clip}.mp4"
        if not coco_path.exists() or not video_path.exists():
            per_clip[clip] = {"status": 0}
            continue
        gt = {int(f["frame_index"]): f["visibility"] for f in json.loads(gt_path.read_text())["frames"]}
        dets = _best_det_by_frame(json.loads(coco_path.read_text()))
        det_frames = sorted(dets)

        candidates: List[Tuple[int, List[float], float]] = []
        import bisect

        for f in sorted(k for k, v in gt.items() if v == "visible"):
            if f in dets:
                continue
            i = bisect.bisect_left(det_frames, f)
            fb = det_frames[i - 1] if i > 0 else None
            fa = det_frames[i] if i < len(det_frames) else None
            if fb is None or fa is None:
                continue
            if (f - fb) > MAX_BRACKET_SIDE_FRAMES or (fa - f) > MAX_BRACKET_SIDE_FRAMES:
                continue
            bbox = _interp(fb, fa, f, dets[fb]["bbox"], dets[fa]["bbox"])
            reliability = 1.0 - (fa - fb) / (2.0 * MAX_BRACKET_SIDE_FRAMES)
            candidates.append((f, bbox, reliability))

        rendered = 0
        if candidates:
            clip_dir = out_dir / clip
            clip_dir.mkdir(exist_ok=True)
            cap = cv2.VideoCapture(str(video_path))
            for f, bbox, rel in candidates:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, frame = cap.read()
                row = {
                    "clip": clip,
                    "frame_index": f,
                    "gt_label": "visible",
                    "det_score": round(rel, 3),
                    "bbox_xywh": [round(v, 1) for v in bbox],
                    "source": "flicker_interpolation",
                    "coco_tag": tag,
                }
                if ok and frame is not None:
                    banner = f"{clip} f{f} FLICKER MISS  interp-reliability={rel:.2f}  -> is the box on the ball?"
                    img = _compose_review_image(frame, bbox, banner)
                    fname = f"flicker_{f:06d}_r{int(rel * 100):02d}.jpg"
                    cv2.imwrite(str(clip_dir / fname), img)
                    row["image"] = str((clip_dir / fname).relative_to(REPO_ROOT))
                    rendered += 1
                rows.append(row)
            cap.release()
        per_clip[clip] = {"candidates": len(candidates), "rendered": rendered}

    rows.sort(key=lambda r: r["det_score"], reverse=True)
    manifest = {
        "purpose": "flicker-miss interpolated POSITIVE candidates (v=box on ball -> keep; n=bad box -> drop)",
        "max_bracket_side_frames": MAX_BRACKET_SIDE_FRAMES,
        "total_suspect_frames": len(rows),
        "per_clip": per_clip,
        "rows_sorted_by_score": rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mine bracketed flicker misses into positive-label candidates.")
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    p.add_argument("--coco-tag", default=DEFAULT_TAG)
    p.add_argument("--gt-dir", type=Path, default=DEFAULT_GT)
    p.add_argument("--video-root", type=Path, default=DEFAULT_VIDEOS)
    p.add_argument("--out-dir", type=Path, required=True)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = mine(args.runs_root, args.coco_tag, args.gt_dir, args.video_root, args.out_dir)
    print(f"flicker positive candidates: {manifest['total_suspect_frames']}")
    for clip, s in sorted(manifest["per_clip"].items()):
        if "candidates" in s:
            print(f"  {clip:<22} candidates={s['candidates']:<4} rendered={s['rendered']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
