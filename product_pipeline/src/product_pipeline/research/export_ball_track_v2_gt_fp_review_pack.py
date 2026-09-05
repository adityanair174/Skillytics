"""Export a GT *false-positive* review pack for BallTrackV2 paired_benchmark_v2.

Purpose: surface likely GT LABEL ERRORS. The paired_benchmark_v2 GT systematically
mislabels real balls as `occluded`/`out_of_frame`, which penalizes high-recall
models (counted as FP, denied recall credit). This tool finds every frame where the
GT says the ball is NOT cleanly visible but the *detector* fired a confident ball
box, renders an annotated frame + zoom crop, and ranks them by score so the labeler
can quickly flip the true mislabels back to `visible`.

It joins, per clip:
  * GT frames with visibility in {occluded, out_of_frame}
  * the highest-recall COCO detections available (finer_tiling_4x8 > hybrid_moderate)
  * the source video, for rendering

Output: <out-dir>/<clip>/fp_<frame>_s<score>.jpg crops + a combined manifest.json
and index.md sorted by detection score (highest = most likely a real, mislabeled ball).

Usage:
    PYTHONPATH=product_pipeline/src .vision/bin/python \
      -m product_pipeline.research.export_ball_track_v2_gt_fp_review_pack \
      --out-dir data_output/ball_track_v2_gt/paired_benchmark_v2/fp_review_pack
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
GT_DIR = REPO_ROOT / "data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"
RUNS_ROOT = REPO_ROOT / "data_output/ball_track_v2_runs"
# Prefer the in-repo copy (no macOS Desktop TCC prompt); fall back to Desktop.
_REPO_VIDEOS = REPO_ROOT / "data/test_videos/paired_benchmark_v2"
_DESKTOP_VIDEOS = Path.home() / "Desktop/Footy-videos-Adi/test_videos/paired_benchmark_v2"
VIDEO_ROOT = _REPO_VIDEOS if _REPO_VIDEOS.exists() else _DESKTOP_VIDEOS
NON_VISIBLE = {"occluded", "out_of_frame"}
# Preference order for which run's detections to audit (highest recall first).
# The staticfiltered phase2h dir has dead-ball detections pre-removed so the
# reviewer is not re-asked about known stationary sideline balls.
COCO_PREFERENCE = [
    ("paired_benchmark_v2_phase2h_fpneg_staticfiltered", "finer_tiling_4x8_phase2h_fpneg"),
    ("paired_benchmark_v2_phase2g_finer_tiling_4x8_exit_gate", "finer_tiling_4x8_phase2g_exit_gate"),
    ("paired_benchmark_v2_phase2g_finer_tiling_4x8", "finer_tiling_4x8"),
    ("paired_benchmark_v2", "hybrid_moderate"),
]


def _resolve_coco(clip: str) -> Optional[Tuple[Path, str]]:
    for run_dir, tag in COCO_PREFERENCE:
        p = RUNS_ROOT / run_dir / clip / f"detections_coco_{tag}.json"
        if p.exists():
            return p, tag
    return None


def _load_detections_by_frame(coco_path: Path, include_predictions: bool) -> Dict[int, dict]:
    """frame_index -> best (max-score) ball annotation on that frame."""
    coco = json.loads(coco_path.read_text())
    id_to_frame = {im["id"]: int(im["frame_index"]) for im in coco["images"]}
    best: Dict[int, dict] = {}
    for ann in coco["annotations"]:
        if not include_predictions and ann.get("source") != "detection":
            continue
        fi = id_to_frame.get(ann["image_id"])
        if fi is None:
            continue
        if fi not in best or ann.get("score", 0.0) > best[fi].get("score", 0.0):
            best[fi] = ann
    return best


def _compose_review_image(frame: np.ndarray, bbox_xywh: List[float], banner: str) -> np.ndarray:
    h, w = frame.shape[:2]
    x, y, bw, bh = bbox_xywh
    cx, cy = x + bw / 2.0, y + bh / 2.0

    # Full frame (downscaled to width 960) with box drawn.
    full = frame.copy()
    cv2.rectangle(full, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 0, 255), 2)
    cv2.circle(full, (int(cx), int(cy)), 18, (0, 255, 255), 2)
    scale = 960.0 / w
    full = cv2.resize(full, (960, int(h * scale)))

    # Zoom crop: pad box by 6x, square, upscale to 360.
    pad = max(bw, bh) * 6 + 30
    x0, y0 = int(max(0, cx - pad)), int(max(0, cy - pad))
    x1, y1 = int(min(w, cx + pad)), int(min(h, cy + pad))
    crop = frame[y0:y1, x0:x1].copy()
    if crop.size:
        # redraw box in crop coords
        cv2.rectangle(crop, (int(x - x0), int(y - y0)), (int(x + bw - x0), int(y + bh - y0)), (0, 0, 255), 1)
        crop = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_NEAREST)
    else:
        crop = np.zeros((360, 360, 3), dtype=np.uint8)

    # Stack crop to the right of the full frame (match heights).
    fh = full.shape[0]
    if crop.shape[0] != fh:
        cw = int(crop.shape[1] * fh / crop.shape[0])
        crop = cv2.resize(crop, (cw, fh))
    combo = np.hstack([full, crop])

    banner_h = 34
    out = np.zeros((combo.shape[0] + banner_h, combo.shape[1], 3), dtype=np.uint8)
    out[banner_h:, :] = combo
    cv2.putText(out, banner, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def export(out_dir: Path, min_score: float, include_predictions: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []
    per_clip_summary: Dict[str, dict] = {}

    gt_files = sorted(GT_DIR.glob("*.gt.json"))
    for gt_path in gt_files:
        clip = gt_path.name.replace(".gt.json", "")
        coco = _resolve_coco(clip)
        video = VIDEO_ROOT / f"{clip}.mp4"
        if coco is None or not video.exists():
            per_clip_summary[clip] = {"status": "skipped", "reason": "no_coco" if coco is None else "no_video"}
            continue
        coco_path, tag = coco
        gt = json.loads(gt_path.read_text())
        nonvis = {int(f["frame_index"]): f["visibility"] for f in gt["frames"] if f.get("visibility") in NON_VISIBLE}
        dets = _load_detections_by_frame(coco_path, include_predictions)

        suspects = []
        for fi, label in sorted(nonvis.items()):
            ann = dets.get(fi)
            if ann is None or ann.get("score", 0.0) < min_score:
                continue
            suspects.append((fi, label, ann))

        clip_dir = out_dir / clip
        rendered = 0
        if suspects:
            clip_dir.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(video))
            for fi, label, ann in suspects:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                score = float(ann.get("score", 0.0))
                row = {
                    "clip": clip,
                    "frame_index": fi,
                    "gt_label": label,
                    "det_score": score,
                    "bbox_xywh": ann["bbox"],
                    "source": ann.get("source"),
                    "coco_tag": tag,
                }
                if ok and frame is not None:
                    banner = f"{clip} f{fi} GT={label} score={score:.3f} src={ann.get('source')}  -> is there really a ball in the box?"
                    img = _compose_review_image(frame, ann["bbox"], banner)
                    fname = f"fp_{fi:06d}_s{int(score * 1000):03d}.jpg"
                    cv2.imwrite(str(clip_dir / fname), img)
                    row["image"] = str((clip_dir / fname).relative_to(REPO_ROOT))
                    rendered += 1
                all_rows.append(row)
            cap.release()

        per_clip_summary[clip] = {
            "status": "ok",
            "coco_tag": tag,
            "nonvis_gt_frames": len(nonvis),
            "suspect_frames": len(suspects),
            "rendered": rendered,
        }

    all_rows.sort(key=lambda r: r["det_score"], reverse=True)
    manifest = {
        "purpose": "GT false-positive review: non-visible GT frames with a confident detector hit (likely mislabels)",
        "min_score": min_score,
        "include_predictions": include_predictions,
        "total_suspect_frames": len(all_rows),
        "per_clip": per_clip_summary,
        "rows_sorted_by_score": all_rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Markdown index
    lines = [
        "# Ball GT false-positive review pack",
        "",
        f"Suspect frames (GT=non-visible but detector fired, score>={min_score}): **{len(all_rows)}**",
        "",
        "These are frames where a high-recall config detected a confident ball but GT",
        "says occluded/out_of_frame. Eyeball each crop: if a real ball is in the red box,",
        "the GT is mislabeled — flip it to `visible` in the labeler.",
        "",
        "## Per-clip",
        "",
        "| clip | coco | non-visible GT | suspects |",
        "|---|---|---|---|",
    ]
    for clip, s in sorted(per_clip_summary.items()):
        if s.get("status") == "ok":
            lines.append(f"| {clip} | {s['coco_tag']} | {s['nonvis_gt_frames']} | {s['suspect_frames']} |")
        else:
            lines.append(f"| {clip} | _{s.get('reason', 'skipped')}_ | - | - |")
    lines += ["", "## Top suspects (highest detector score = most likely real ball)", ""]
    for r in all_rows[:40]:
        lines.append(
            f"- `{r['clip']}` f{r['frame_index']} GT={r['gt_label']} "
            f"score={r['det_score']:.3f} src={r.get('source')}  → {r.get('image', '(no render)')}"
        )
    (out_dir / "index.md").write_text("\n".join(lines))
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export GT false-positive (likely mislabel) review pack.")
    p.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "data_output/ball_track_v2_gt/paired_benchmark_v2/fp_review_pack"
    )
    p.add_argument("--min-score", type=float, default=0.30, help="Only review detector hits at/above this score.")
    p.add_argument(
        "--include-predictions",
        action="store_true",
        help="Also include coasted prediction frames (default: detections only).",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = export(args.out_dir, args.min_score, args.include_predictions)
    print(f"Suspect frames: {manifest['total_suspect_frames']}  -> {args.out_dir}")
    for clip, s in sorted(manifest["per_clip"].items()):
        if s.get("status") == "ok":
            print(
                f"  {clip:<22} coco={s['coco_tag']:<18} nonvis_gt={s['nonvis_gt_frames']:<4} suspects={s['suspect_frames']}"
            )
        else:
            print(f"  {clip:<22} SKIPPED ({s.get('reason')})")
    print(f"\nReview index: {args.out_dir / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
