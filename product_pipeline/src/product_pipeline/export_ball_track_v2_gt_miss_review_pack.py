from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from product_pipeline.export_ball_track_v2_gt_frames import (
    _compose_export_frame,
    _load_gt_payload,
    _open_video,
    _read_frame,
)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _window_frame_rows(
    ordered_frames: List[Dict[str, Any]],
    *,
    start_frame_index: int,
    end_frame_index: int,
    context_labeled_frames: int,
) -> List[Dict[str, Any]]:
    in_window_positions = [
        idx
        for idx, row in enumerate(ordered_frames)
        if start_frame_index <= int(row["frame_index"]) <= end_frame_index
    ]
    if not in_window_positions:
        return []

    start_pos = max(0, min(in_window_positions) - max(0, int(context_labeled_frames)))
    end_pos = min(len(ordered_frames) - 1, max(in_window_positions) + max(0, int(context_labeled_frames)))
    return ordered_frames[start_pos : end_pos + 1]


def export_miss_review_pack(
    *,
    gt_eval_report_json: Path,
    out_dir: Path,
    top_n_windows: int = 5,
    context_labeled_frames: int = 2,
    include_annotated: bool = True,
) -> Dict[str, Any]:
    report = _load_json(gt_eval_report_json)
    gt_json = Path(str(report.get("gt_json", "")))
    if not gt_json.exists():
        raise FileNotFoundError(f"GT JSON not found in report: {gt_json}")

    gt_metadata, ordered_frames = _load_gt_payload(gt_json)
    clip_id = str(gt_metadata.get("clip_id", gt_json.stem.replace(".gt", "")))
    label = str(gt_metadata.get("label", clip_id))
    raw_video = Path(str(gt_metadata.get("video", "")))
    if not raw_video.exists():
        raise FileNotFoundError(f"Raw video not found for {clip_id}: {raw_video}")

    tracker_artifacts = gt_metadata.get("tracker_artifacts", {})
    annotated_video = Path(str(tracker_artifacts.get("annotated_video", "")))
    use_annotated = include_annotated and annotated_video.exists()
    fps = _safe_float(report.get("tracker_info", {}).get("fps"), 30.0)

    visible_metrics = report.get("visible_frame_metrics", {})
    miss_windows = list(visible_metrics.get("visible_miss_windows_head", []))[: max(0, int(top_n_windows))]

    clip_dir = out_dir / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    raw_cap = _open_video(raw_video)
    ann_cap = _open_video(annotated_video) if use_annotated else None
    pack_windows: List[Dict[str, Any]] = []

    try:
        for idx, window in enumerate(miss_windows, start=1):
            start_frame_index = _safe_int(window.get("start_frame_index"), -1)
            end_frame_index = _safe_int(window.get("end_frame_index"), -1)
            if start_frame_index < 0 or end_frame_index < start_frame_index:
                continue

            selected_rows = _window_frame_rows(
                ordered_frames,
                start_frame_index=start_frame_index,
                end_frame_index=end_frame_index,
                context_labeled_frames=context_labeled_frames,
            )
            window_slug = f"w{idx:02d}_{start_frame_index:06d}_{end_frame_index:06d}"
            window_dir = clip_dir / window_slug
            window_dir.mkdir(parents=True, exist_ok=True)

            selected_export_rows: List[Dict[str, Any]] = []
            for row in selected_rows:
                frame_index = int(row["frame_index"])
                visibility = str(row["visibility"])
                role = "core_miss" if start_frame_index <= frame_index <= end_frame_index else "context"
                tracker_state = "tracker_miss" if role == "core_miss" else "context"
                notes = str(row["notes"])
                review_notes = f"review:{window_slug} {role} {tracker_state}"
                if notes:
                    review_notes = f"{notes} | {review_notes}"

                raw_frame = _read_frame(raw_cap, frame_index, raw_video)
                annotated_frame = _read_frame(ann_cap, frame_index, annotated_video) if ann_cap is not None else None
                canvas = _compose_export_frame(
                    raw_frame=raw_frame,
                    annotated_frame=annotated_frame,
                    clip_id=clip_id,
                    frame_index=frame_index,
                    visibility=visibility,
                    notes=review_notes,
                )
                image_name = f"f{frame_index:06d}_{visibility}_{role}.jpg"
                image_path = window_dir / image_name
                import cv2

                if not cv2.imwrite(str(image_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise IOError(f"Failed to write review frame export: {image_path}")

                selected_export_rows.append(
                    {
                        "frame_index": frame_index,
                        "visibility": visibility,
                        "role": role,
                        "notes": notes,
                        "image_path": str(image_path),
                    }
                )

            pack_windows.append(
                {
                    "rank": idx,
                    "window_id": window_slug,
                    "start_frame_index": start_frame_index,
                    "end_frame_index": end_frame_index,
                    "length_labeled_frames": _safe_int(window.get("length_labeled_frames"), 0),
                    "start_sec": _safe_float(window.get("start_sec"), start_frame_index / fps if fps > 0 else 0.0),
                    "end_sec": _safe_float(window.get("end_sec"), end_frame_index / fps if fps > 0 else 0.0),
                    "duration_sec": _safe_float(window.get("duration_sec"), 0.0),
                    "selected_frame_count": len(selected_export_rows),
                    "frames": selected_export_rows,
                }
            )
    finally:
        raw_cap.release()
        if ann_cap is not None:
            ann_cap.release()

    manifest = {
        "clip_id": clip_id,
        "label": label,
        "gt_eval_report_json": str(gt_eval_report_json),
        "gt_json": str(gt_json),
        "raw_video": str(raw_video),
        "annotated_video": str(annotated_video) if use_annotated else "",
        "review_pack_dir": str(clip_dir),
        "visible_recall": _safe_float(visible_metrics.get("visible_recall"), 0.0),
        "visible_hits": _safe_int(visible_metrics.get("visible_hits"), 0),
        "visible_misses": _safe_int(visible_metrics.get("visible_misses"), 0),
        "top_window_count": len(pack_windows),
        "windows": pack_windows,
    }
    manifest_path = clip_dir / "review_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = [
        f"# {label} Miss Review Pack",
        "",
        f"- Clip ID: `{clip_id}`",
        f"- Visible recall: `{manifest['visible_recall']:.3f}`",
        f"- Visible hits: `{manifest['visible_hits']}`",
        f"- Visible misses: `{manifest['visible_misses']}`",
        f"- Source report: `{gt_eval_report_json}`",
        "",
        "## Windows",
        "",
    ]
    for window in pack_windows:
        lines.extend(
            [
                f"### {window['window_id']}",
                f"- Labeled miss window: `{window['start_frame_index']}-{window['end_frame_index']}`",
                f"- Length: `{window['length_labeled_frames']} labeled frames`",
                f"- Time: `{window['start_sec']:.2f}s - {window['end_sec']:.2f}s`",
                f"- Review frames: `{window['selected_frame_count']}`",
                "",
            ]
        )
    (clip_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a focused miss-review pack from a BallTrackV2 GT evaluation report."
    )
    parser.add_argument("--gt-eval-report-json", type=Path, required=True, help="Per-clip GT eval report JSON.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output root for review pack exports.")
    parser.add_argument("--top-n-windows", type=int, default=5, help="Number of top visible miss windows to export.")
    parser.add_argument(
        "--context-labeled-frames",
        type=int,
        default=2,
        help="Number of labeled GT frames to include before and after each miss window.",
    )
    parser.add_argument("--raw-only", action="store_true", help="Do not include the annotated tracker frame pane.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.gt_eval_report_json.exists():
        raise FileNotFoundError(f"GT eval report not found: {args.gt_eval_report_json}")

    manifest = export_miss_review_pack(
        gt_eval_report_json=args.gt_eval_report_json,
        out_dir=args.out_dir,
        top_n_windows=args.top_n_windows,
        context_labeled_frames=args.context_labeled_frames,
        include_annotated=not bool(args.raw_only),
    )
    print("== BallTrackV2 GT Miss Review Pack ==")
    print(
        f"clip={manifest['clip_id']} visible_recall={manifest['visible_recall']:.3f} "
        f"windows={manifest['top_window_count']}"
    )
    print(f"Saved review pack: {Path(manifest['review_pack_dir'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
