from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _scale_bbox_xyxy(raw_bbox: Any, scale_x: float, scale_y: float) -> Optional[List[float]]:
    if raw_bbox is None:
        return None
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        raise ValueError(f"bbox_xyxy must be a 4-item list, got: {raw_bbox!r}")
    x1, y1, x2, y2 = [float(v) for v in raw_bbox]
    return [
        x1 * scale_x,
        y1 * scale_y,
        x2 * scale_x,
        y2 * scale_y,
    ]


def _target_video_path(target_video_root: Optional[Path], clip_id: str) -> Optional[str]:
    if target_video_root is None:
        return None
    return str(target_video_root / f"{clip_id}.mp4")


def _scale_gt_json(
    *,
    source_gt_json: Path,
    output_gt_json: Path,
    scale_x: float,
    scale_y: float,
    target_video: Optional[str],
) -> Dict[str, Any]:
    payload = _load_json(source_gt_json)
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"GT JSON must contain a frames list: {source_gt_json}")

    scaled = deepcopy(payload)
    scaled["source_gt_json"] = str(source_gt_json)
    scaled["coordinate_transform"] = {
        "type": "scale_xy",
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
    }
    if target_video is not None:
        scaled["source_video"] = str(payload.get("video", ""))
        scaled["video"] = target_video

    scaled_frames: List[Dict[str, Any]] = []
    for row in frames:
        if not isinstance(row, dict):
            raise ValueError(f"GT frame entry must be an object: {row!r}")
        scaled_row = deepcopy(row)
        if "bbox_xyxy" in scaled_row:
            scaled_row["bbox_xyxy"] = _scale_bbox_xyxy(scaled_row.get("bbox_xyxy"), scale_x, scale_y)
        scaled_frames.append(scaled_row)
    scaled["frames"] = scaled_frames

    output_gt_json.parent.mkdir(parents=True, exist_ok=True)
    output_gt_json.write_text(json.dumps(scaled, indent=2), encoding="utf-8")
    return scaled


def scale_gt_pack_labels(
    *,
    source_manifest_json: Path,
    out_dir: Path,
    scale_x: float,
    scale_y: float,
    target_video_root: Optional[Path] = None,
) -> Dict[str, Any]:
    source = _load_json(source_manifest_json)
    clips = source.get("clips", [])
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a clips list: {source_manifest_json}")

    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = out_dir / "gt_labels"
    reports_dir = out_dir / "reports"
    labels_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    scaled_clips: List[Dict[str, Any]] = []
    for clip in clips:
        clip_id = str(clip.get("clip_id", "")).strip()
        if not clip_id:
            raise ValueError(f"Clip missing clip_id in {source_manifest_json}")
        source_gt_json = Path(str(clip.get("gt_json", "")))
        if not source_gt_json.exists():
            raise FileNotFoundError(f"Source GT JSON not found for {clip_id}: {source_gt_json}")

        target_video = _target_video_path(target_video_root, clip_id)
        scaled_gt_json = labels_dir / f"{clip_id}.gt.json"
        _scale_gt_json(
            source_gt_json=source_gt_json,
            output_gt_json=scaled_gt_json,
            scale_x=scale_x,
            scale_y=scale_y,
            target_video=target_video,
        )

        scaled_clip = deepcopy(clip)
        scaled_clip["gt_json"] = str(scaled_gt_json)
        scaled_clip["gt_eval_report_json"] = str(reports_dir / f"{clip_id}.gt_eval_report.json")
        if target_video is not None:
            scaled_clip["source_input_video"] = str(clip.get("input_video", ""))
            scaled_clip["input_video"] = target_video
        scaled_clips.append(scaled_clip)

    manifest = deepcopy(source)
    manifest["name"] = f"{source.get('name', 'ball_track_v2_gt_pack')}_scaled"
    manifest["source_manifest_json"] = str(source_manifest_json)
    manifest["workspace_dir"] = str(out_dir)
    manifest["coordinate_transform"] = {
        "type": "scale_xy",
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
    }
    manifest["clips"] = scaled_clips

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme = f"""# Scaled BallTrackV2 GT Pack Labels

This workspace scales GT `bbox_xyxy` coordinates for resolution A/B evaluation.

- Source manifest: `{source_manifest_json}`
- Scale X: `{scale_x}`
- Scale Y: `{scale_y}`
- Target video root: `{target_video_root or ""}`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scale BallTrackV2 GT label boxes for resized video evaluation.")
    parser.add_argument("--source-manifest-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scale-x", type=float, required=True)
    parser.add_argument("--scale-y", type=float, required=True)
    parser.add_argument("--target-video-root", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.source_manifest_json.exists():
        raise FileNotFoundError(f"Source manifest not found: {args.source_manifest_json}")

    manifest = scale_gt_pack_labels(
        source_manifest_json=args.source_manifest_json,
        out_dir=args.out_dir,
        scale_x=args.scale_x,
        scale_y=args.scale_y,
        target_video_root=args.target_video_root,
    )
    print("== Scale BallTrackV2 GT Pack Labels ==")
    print(f"workspace={manifest['workspace_dir']} clips={len(manifest['clips'])}")
    print(f"scale_x={args.scale_x:.6f} scale_y={args.scale_y:.6f}")
    print(f"Saved manifest: {Path(manifest['workspace_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
