"""Export ball-detector hard-example frames for labeling, to drive a detector retrain.

The frozen ball tracker's recall gap is dominated by frames where the ball is visible (per
GT) but the detector produced nothing. Those `core_miss` frames are the hardest, most
valuable training examples. This tool extracts them (plus optional `hard_negative`
false-positive frames) from the source footage into a pack the user labels with ball boxes,
then fine-tunes the detector on (Colab/GPU).

Inputs are decoupled from any fixed layout: pass the GT dir, the frozen tracker run dir, and
the video root (the benchmark footage lives outside the repo). Output is per-clip JPEGs plus a
manifest enumerating every frame and its mining role / label status.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

DEFAULT_CLIPS = (
    "anchor_jan19_cam0",
    "anchor_jan19_cam1",
    "jan19_g2_cam0",
    "jan19_g2_cam1",
    "night_cam0",
    "night_cam1",
    "prokick_game1_cam0",
    "prokick_game1_cam1",
    "qf1_cam0",
    "qf1_cam1",
)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _coco_ball_frames(coco: Dict[str, Any]) -> set:
    id_to_frame = {
        im["id"]: int(im.get("frame_index", im.get("id", -1))) for im in coco.get("images", [])
    }
    return {
        id_to_frame[a["image_id"]]
        for a in coco.get("annotations", [])
        if a.get("image_id") in id_to_frame
    }


def _gt_frames_by_visibility(gt: Dict[str, Any]) -> Tuple[set, set]:
    visible, out_of_frame = set(), set()
    for frame in gt.get("frames", []):
        fi = int(frame.get("frame_index", -1))
        vis = str(frame.get("visibility", ""))
        if vis == "visible":
            visible.add(fi)
        elif vis == "out_of_frame":
            out_of_frame.add(fi)
    return visible, out_of_frame


def core_miss_and_hard_neg(gt: Dict[str, Any], coco: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    """core_miss = GT-visible frames with no tracker ball; hard_neg = out-of-frame frames with a ball."""
    ball_frames = _coco_ball_frames(coco)
    visible, out_of_frame = _gt_frames_by_visibility(gt)
    core_miss = sorted(visible - ball_frames)
    hard_neg = sorted(out_of_frame & ball_frames)
    return core_miss, hard_neg


def _extract_frames(
    video_path: Path,
    frame_indices: Sequence[int],
    out_dir: Path,
    *,
    clip_id: str,
    role: str,
) -> List[Dict[str, Any]]:
    if not frame_indices:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    try:
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            file_name = f"{clip_id}_f{int(frame_index):06d}.jpg"
            image_path = out_dir / file_name
            if not cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise IOError(f"Could not write frame image: {image_path}")
            rows.append(
                {
                    "clip_id": clip_id,
                    "frame_index": int(frame_index),
                    "mining_role": role,
                    "label_status": "needs_ball_bbox" if role == "core_miss" else "negative_no_label",
                    "image_path": str(image_path),
                }
            )
    finally:
        cap.release()
    return rows


def export_hard_mining_frames(
    *,
    clips: Sequence[str],
    gt_dir: Path,
    runs_dir: Path,
    video_root: Path,
    out_dir: Path,
    coco_tag: str = "hybrid_moderate",
    include_hard_neg: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: List[Dict[str, Any]] = []
    clip_summaries: List[Dict[str, Any]] = []
    for clip_id in clips:
        gt_path = gt_dir / f"{clip_id}.gt.json"
        coco_path = runs_dir / clip_id / f"detections_coco_{coco_tag}.json"
        video_path = video_root / f"{clip_id}.mp4"
        if not gt_path.exists() or not coco_path.exists():
            clip_summaries.append({"clip_id": clip_id, "status": "missing_gt_or_coco"})
            continue
        if not video_path.exists():
            clip_summaries.append({"clip_id": clip_id, "status": "missing_video", "video": str(video_path)})
            continue
        core_miss, hard_neg = core_miss_and_hard_neg(_load_json(gt_path), _load_json(coco_path))
        rows = _extract_frames(
            video_path, core_miss, out_dir / clip_id / "core_miss", clip_id=clip_id, role="core_miss"
        )
        if include_hard_neg:
            rows += _extract_frames(
                video_path, hard_neg, out_dir / clip_id / "hard_neg", clip_id=clip_id, role="hard_negative"
            )
        manifest_rows.extend(rows)
        clip_summaries.append(
            {
                "clip_id": clip_id,
                "status": "exported",
                "core_miss_count": len(core_miss),
                "hard_neg_count": len(hard_neg),
                "exported_frame_count": len(rows),
            }
        )

    summary = {
        "out_dir": str(out_dir),
        "coco_tag": coco_tag,
        "total_core_miss": sum(int(c.get("core_miss_count", 0)) for c in clip_summaries),
        "total_hard_neg": sum(int(c.get("hard_neg_count", 0)) for c in clip_summaries),
        "total_exported_frames": len(manifest_rows),
        "clips": clip_summaries,
        "frames": manifest_rows,
        "labeling_instructions": (
            "Draw a tight bounding box around the ball on every 'core_miss' frame (these are frames the "
            "detector missed); 'hard_negative' frames contain no ball and need no box. Then convert the "
            "boxes to the detector training format and fine-tune on GPU."
        ),
    }
    (out_dir / "hard_mining_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export ball-detector hard-example frames (core misses) for labeling + retrain."
    )
    parser.add_argument("--gt-dir", type=Path, required=True, help="Dir of <clip_id>.gt.json files.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Frozen tracker run dir (per-clip coco).")
    parser.add_argument("--video-root", type=Path, required=True, help="Dir of <clip_id>.mp4 source videos.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--coco-tag", type=str, default="hybrid_moderate")
    parser.add_argument("--clips", nargs="*", default=list(DEFAULT_CLIPS))
    parser.add_argument("--no-hard-neg", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = export_hard_mining_frames(
        clips=args.clips,
        gt_dir=args.gt_dir,
        runs_dir=args.runs_dir,
        video_root=args.video_root,
        out_dir=args.out_dir,
        coco_tag=str(args.coco_tag),
        include_hard_neg=not args.no_hard_neg,
    )
    print("== Ball Hard-Mining Frame Export ==")
    print(
        f"core_miss={summary['total_core_miss']} hard_neg={summary['total_hard_neg']} "
        f"exported={summary['total_exported_frames']}"
    )
    print(f"Saved pack: {Path(summary['out_dir']) / 'hard_mining_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
