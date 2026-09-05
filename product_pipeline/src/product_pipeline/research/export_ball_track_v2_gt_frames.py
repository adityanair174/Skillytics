from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_gt_payload(gt_json: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    payload = _load_json(gt_json)
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"GT JSON must contain a 'frames' list: {gt_json}")

    ordered_frames: List[Dict[str, Any]] = []
    for item in frames:
        if not isinstance(item, dict):
            raise ValueError(f"GT frame entry must be an object: {item!r}")
        frame_index = _safe_int(item.get("frame_index"), -1)
        if frame_index < 0:
            raise ValueError(f"GT frame entry missing valid frame_index: {item!r}")
        ordered_frames.append(
            {
                "frame_index": frame_index,
                "visibility": str(item.get("visibility", "todo")),
                "notes": str(item.get("notes", "")),
            }
        )

    ordered_frames.sort(key=lambda row: int(row["frame_index"]))
    metadata = {key: value for key, value in payload.items() if key != "frames"}
    return metadata, ordered_frames


def _open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return cap


def _read_frame(cap: cv2.VideoCapture, frame_index: int, video_path: Path) -> np.ndarray:
    ok = cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    if not ok:
        raise ValueError(f"Failed to seek frame {frame_index} in {video_path}")
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError(f"Failed to read frame {frame_index} in {video_path}")
    return frame


def _with_banner(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    line_height = 28
    padding = 14
    banner_h = padding * 2 + line_height * len(lines)
    canvas = cv2.copyMakeBorder(
        image,
        banner_h,
        0,
        0,
        0,
        borderType=cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    y = padding + 20
    for line in lines:
        cv2.putText(canvas, line, (padding, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_height
    return canvas


def _compose_export_frame(
    *,
    raw_frame: np.ndarray,
    annotated_frame: Optional[np.ndarray],
    clip_id: str,
    frame_index: int,
    visibility: str,
    notes: str,
) -> np.ndarray:
    composite = raw_frame
    lines = [
        f"{clip_id} | frame {frame_index} | visibility={visibility}",
        "left: raw frame" + (" | right: tracker annotated" if annotated_frame is not None else ""),
    ]
    if notes:
        lines.append(f"notes: {notes}")

    if annotated_frame is not None:
        if annotated_frame.shape[0] != raw_frame.shape[0]:
            scale = raw_frame.shape[0] / float(annotated_frame.shape[0])
            width = max(1, int(round(float(annotated_frame.shape[1]) * scale)))
            annotated_frame = cv2.resize(annotated_frame, (width, raw_frame.shape[0]), interpolation=cv2.INTER_AREA)
        separator = np.full((raw_frame.shape[0], 12, 3), 32, dtype=np.uint8)
        composite = np.concatenate([raw_frame, separator, annotated_frame], axis=1)

    return _with_banner(composite, lines)


def export_gt_frames(
    *,
    gt_json: Path,
    out_dir: Path,
    overwrite: bool = False,
    include_annotated: bool = True,
) -> Dict[str, Any]:
    metadata, frames = _load_gt_payload(gt_json)
    clip_id = str(metadata.get("clip_id", gt_json.stem.replace(".gt", "")))
    label = str(metadata.get("label", clip_id))
    raw_video = Path(str(metadata.get("video", "")))
    if not raw_video.exists():
        raise FileNotFoundError(f"Raw video not found for {clip_id}: {raw_video}")

    tracker_artifacts = metadata.get("tracker_artifacts", {})
    annotated_video = Path(str(tracker_artifacts.get("annotated_video", "")))
    use_annotated = include_annotated and annotated_video.exists()

    clip_dir = out_dir / clip_id
    frames_dir = clip_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    raw_cap = _open_video(raw_video)
    ann_cap = _open_video(annotated_video) if use_annotated else None
    exported_frames: List[Dict[str, Any]] = []

    try:
        for item in frames:
            frame_index = int(item["frame_index"])
            visibility = str(item["visibility"])
            notes = str(item["notes"])
            image_name = f"f{frame_index:06d}_{visibility}.jpg"
            image_path = frames_dir / image_name
            if overwrite or not image_path.exists():
                raw_frame = _read_frame(raw_cap, frame_index, raw_video)
                annotated_frame = None
                if ann_cap is not None:
                    annotated_frame = _read_frame(ann_cap, frame_index, annotated_video)
                canvas = _compose_export_frame(
                    raw_frame=raw_frame,
                    annotated_frame=annotated_frame,
                    clip_id=clip_id,
                    frame_index=frame_index,
                    visibility=visibility,
                    notes=notes,
                )
                if not cv2.imwrite(str(image_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise IOError(f"Failed to write frame export: {image_path}")

            exported_frames.append(
                {
                    "frame_index": frame_index,
                    "visibility": visibility,
                    "notes": notes,
                    "image_path": str(image_path),
                }
            )
    finally:
        raw_cap.release()
        if ann_cap is not None:
            ann_cap.release()

    index = {
        "clip_id": clip_id,
        "label": label,
        "gt_json": str(gt_json),
        "raw_video": str(raw_video),
        "annotated_video": str(annotated_video) if use_annotated else "",
        "frames_dir": str(frames_dir),
        "frame_export_count": int(len(exported_frames)),
        "frames": exported_frames,
    }
    index_path = clip_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def export_gt_pack_frames(
    *,
    manifest_json: Path,
    out_dir: Path,
    overwrite: bool = False,
    include_annotated: bool = True,
) -> Dict[str, Any]:
    manifest = _load_json(manifest_json)
    clips = manifest.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {manifest_json}")

    out_dir.mkdir(parents=True, exist_ok=True)
    exports: List[Dict[str, Any]] = []
    for clip in clips:
        gt_json = Path(str(clip.get("gt_json", "")))
        exports.append(
            export_gt_frames(
                gt_json=gt_json,
                out_dir=out_dir,
                overwrite=overwrite,
                include_annotated=include_annotated,
            )
        )

    summary = {
        "manifest_json": str(manifest_json),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "workspace_dir": str(manifest.get("workspace_dir", "")),
        "frame_export_root": str(out_dir),
        "clip_export_count": int(len(exports)),
        "clips": [
            {
                "clip_id": str(item["clip_id"]),
                "label": str(item["label"]),
                "frames_dir": str(item["frames_dir"]),
                "frame_export_count": int(item["frame_export_count"]),
            }
            for item in exports
        ],
    }
    summary_path = out_dir / "frame_exports_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export sampled GT frames to still images for easier labeling.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gt-json", type=Path, help="Single GT JSON file to export.")
    group.add_argument("--manifest-json", type=Path, help="GT workspace manifest to export as a pack.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for frame exports.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing exported frame images.")
    parser.add_argument("--raw-only", action="store_true", help="Do not include the annotated tracker frame pane.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    include_annotated = not bool(args.raw_only)

    if args.gt_json is not None:
        gt_json = args.gt_json
        if not gt_json.exists():
            raise FileNotFoundError(f"GT JSON not found: {gt_json}")
        out_dir = args.out_dir or (gt_json.parent.parent / "frame_exports")
        result = export_gt_frames(
            gt_json=gt_json,
            out_dir=out_dir,
            overwrite=bool(args.overwrite),
            include_annotated=include_annotated,
        )
        print("== BallTrackV2 GT Frame Export ==")
        print(f"clip_id={result['clip_id']} frames={result['frame_export_count']}")
        print(f"frames_dir={result['frames_dir']}")
        return 0

    manifest_json = args.manifest_json
    if manifest_json is None or not manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {manifest_json}")
    out_dir = args.out_dir or (manifest_json.parent / "frame_exports")
    summary = export_gt_pack_frames(
        manifest_json=manifest_json,
        out_dir=out_dir,
        overwrite=bool(args.overwrite),
        include_annotated=include_annotated,
    )
    print("== BallTrackV2 GT Frame Export Pack ==")
    print(f"clips={summary['clip_export_count']}")
    print(f"frame_export_root={summary['frame_export_root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
