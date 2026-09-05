from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2

from product_pipeline.research.evaluate_ball_track_v2_gt import _load_tracker_frames
from product_pipeline.research.export_ball_track_v2_gt_frames import _load_gt_payload, _open_video, _read_frame

DEFAULT_CLIPS = ("anchor_jan19_cam0", "anchor_jan19_cam1")
ROLE_PRIORITY = {"core_miss": 3, "visible_context": 2, "hard_negative": 1}


@dataclass(frozen=True)
class MiningExample:
    clip_id: str
    label: str
    source_video: Path
    gt_json: Path
    coco_json: Path
    window_id: str
    frame_index: int
    visibility: str
    mining_role: str
    label_status: str
    annotation_required: bool
    notes: str
    source_window_ids: Tuple[str, ...]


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


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _review_manifest_path(clip_id: str) -> Path:
    return (
        _repo_root()
        / "data_output"
        / "ball_track_v2_gt"
        / "paired_benchmark_v2"
        / "miss_review_packs"
        / clip_id
        / "review_manifest.json"
    )


def _xyxy_to_xywh(bbox_xyxy: Any) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def _frame_note(window_row: Dict[str, Any], mining_role: str) -> str:
    pieces = []
    notes = str(window_row.get("notes", "")).strip()
    if notes:
        pieces.append(notes)
    pieces.append(f"mining_role={mining_role}")
    pieces.append(f"visibility={window_row.get('visibility', '')}")
    return " | ".join(pieces)


def _pick_context_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    visibility: str,
    core_center: float,
    limit: int,
) -> List[Dict[str, Any]]:
    candidates = [row for row in rows if str(row.get("visibility", "")).strip().lower() == visibility]
    candidates.sort(
        key=lambda row: (
            abs(_safe_int(row.get("frame_index"), -1) - core_center),
            _safe_int(row.get("frame_index"), -1),
        )
    )
    return candidates[: max(0, int(limit))]


def _selected_rows_for_window(
    window: Dict[str, Any],
    *,
    max_visible_context_per_window: int,
    max_negative_context_per_window: int,
) -> List[Tuple[Dict[str, Any], str, str, bool]]:
    rows = list(window.get("frames", []))
    core_rows = [row for row in rows if str(row.get("role", "")) == "core_miss"]
    visible_context_rows = [row for row in rows if str(row.get("role", "")) == "context"]
    core_center = (
        sum(_safe_int(row.get("frame_index"), 0) for row in core_rows) / float(len(core_rows)) if core_rows else 0.0
    )

    selected: List[Tuple[Dict[str, Any], str, str, bool]] = []
    for row in core_rows:
        if str(row.get("visibility", "")).strip().lower() != "visible":
            continue
        selected.append((row, "core_miss", "positive", True))

    for row in _pick_context_rows(
        visible_context_rows,
        visibility="visible",
        core_center=core_center,
        limit=max_visible_context_per_window,
    ):
        selected.append((row, "visible_context", "positive", True))

    negative_rows = [
        row
        for row in visible_context_rows
        if str(row.get("visibility", "")).strip().lower() in {"occluded", "out_of_frame"}
    ]
    negative_rows.sort(
        key=lambda row: (
            abs(_safe_int(row.get("frame_index"), -1) - core_center),
            _safe_int(row.get("frame_index"), -1),
        )
    )
    for row in negative_rows[: max(0, int(max_negative_context_per_window))]:
        selected.append((row, "hard_negative", "negative", False))

    return selected


def _merge_examples(examples: Iterable[MiningExample]) -> List[MiningExample]:
    merged: Dict[Tuple[str, int], MiningExample] = {}
    for example in examples:
        key = (example.clip_id, example.frame_index)
        current = merged.get(key)
        if current is None:
            merged[key] = example
            continue
        current_priority = ROLE_PRIORITY.get(current.mining_role, 0)
        new_priority = ROLE_PRIORITY.get(example.mining_role, 0)
        if new_priority > current_priority:
            base = example
            other = current
        else:
            base = current
            other = example
        merged[key] = MiningExample(
            clip_id=base.clip_id,
            label=base.label,
            source_video=base.source_video,
            gt_json=base.gt_json,
            coco_json=base.coco_json,
            window_id=base.window_id,
            frame_index=base.frame_index,
            visibility=base.visibility,
            mining_role=base.mining_role,
            label_status=base.label_status,
            annotation_required=base.annotation_required or other.annotation_required,
            notes=base.notes,
            source_window_ids=tuple(sorted(set(base.source_window_ids + other.source_window_ids))),
        )
    return sorted(
        merged.values(),
        key=lambda row: (
            row.clip_id,
            row.frame_index,
            -ROLE_PRIORITY.get(row.mining_role, 0),
        ),
    )


def _build_examples_for_manifest(
    manifest_path: Path,
    *,
    max_visible_context_per_window: int,
    max_negative_context_per_window: int,
) -> List[MiningExample]:
    manifest = _load_json(manifest_path)
    clip_id = str(manifest.get("clip_id", manifest_path.parent.name))
    label = str(manifest.get("label", clip_id))
    gt_json = Path(str(manifest.get("gt_json", "")))
    coco_json = Path(str(manifest.get("gt_eval_report_json", "")))
    gt_metadata, _ = _load_gt_payload(gt_json)
    source_video = Path(str(gt_metadata.get("video", "")))
    if not source_video.exists():
        source_video = Path(str(manifest.get("raw_video", "")))
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found for {clip_id}: {source_video}")

    report = _load_json(Path(str(manifest.get("gt_eval_report_json", ""))))
    candidate_coco = Path(str(report.get("coco_json", "")))
    if candidate_coco.exists():
        coco_json = candidate_coco
    elif not coco_json.exists():
        raise FileNotFoundError(f"COCO JSON not found for {clip_id}")

    out: List[MiningExample] = []
    for window in manifest.get("windows", []):
        window_id = str(window.get("window_id", "window"))
        for row, mining_role, label_status, annotation_required in _selected_rows_for_window(
            window,
            max_visible_context_per_window=max_visible_context_per_window,
            max_negative_context_per_window=max_negative_context_per_window,
        ):
            visibility = str(row.get("visibility", "")).strip().lower()
            frame_index = _safe_int(row.get("frame_index"), -1)
            if frame_index < 0:
                continue
            out.append(
                MiningExample(
                    clip_id=clip_id,
                    label=label,
                    source_video=source_video,
                    gt_json=gt_json,
                    coco_json=coco_json,
                    window_id=window_id,
                    frame_index=frame_index,
                    visibility=visibility,
                    mining_role=mining_role,
                    label_status=label_status,
                    annotation_required=annotation_required,
                    notes=_frame_note(row, mining_role),
                    source_window_ids=(window_id,),
                )
            )
    return _merge_examples(out)


def bootstrap_anchor_ball_hard_mining_pack(
    *,
    out_dir: Path,
    review_manifest_paths: List[Path],
    max_visible_context_per_window: int,
    max_negative_context_per_window: int,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    examples: List[MiningExample] = []
    for path in review_manifest_paths:
        if not path.exists():
            raise FileNotFoundError(path)
        examples.extend(
            _build_examples_for_manifest(
                path,
                max_visible_context_per_window=max_visible_context_per_window,
                max_negative_context_per_window=max_negative_context_per_window,
            )
        )
    examples = _merge_examples(examples)

    videos = sorted({example.source_video for example in examples})
    caps = {video: _open_video(video) for video in videos}
    tracker_cache: Dict[Path, Dict[int, Dict[str, Any]]] = {}
    for example in examples:
        if example.coco_json not in tracker_cache:
            _, best_by_frame = _load_tracker_frames(example.coco_json)
            tracker_cache[example.coco_json] = best_by_frame

    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    triage_images: List[Dict[str, Any]] = []
    triage_state_records: Dict[str, Dict[str, Any]] = {}
    manifest_rows: List[Dict[str, Any]] = []
    summary_counts: Dict[str, int] = {
        "image_count": 0,
        "positive_count": 0,
        "negative_count": 0,
        "annotation_required_count": 0,
        "seed_annotation_count": 0,
        "core_miss_count": 0,
        "visible_context_count": 0,
        "hard_negative_count": 0,
    }

    ann_id = 1
    for image_id, example in enumerate(examples, start=1):
        cap = caps[example.source_video]
        frame = _read_frame(cap, example.frame_index, example.source_video)
        height, width = frame.shape[:2]
        file_name = (
            f"{example.clip_id}__{example.window_id}__frame_{example.frame_index:06d}__{example.mining_role}.jpg"
        )
        rel_path = Path("images") / file_name
        out_path = out_dir / rel_path
        if not cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise IOError(f"Failed to write mining frame: {out_path}")

        tracker_row = tracker_cache.get(example.coco_json, {}).get(example.frame_index)
        image_obj = {
            "id": image_id,
            "width": int(width),
            "height": int(height),
            "file_name": str(rel_path),
            "source_video": str(example.source_video),
            "source_clip_id": example.clip_id,
            "source_label": example.label,
            "frame_index": int(example.frame_index),
            "time_sec": round(float(example.frame_index / 30.0), 3),
            "label_status": example.label_status,
            "visibility": example.visibility,
            "mining_role": example.mining_role,
            "annotation_required": bool(example.annotation_required),
            "source_window_ids": list(example.source_window_ids),
            "notes": example.notes,
        }
        coco_images.append(dict(image_obj))
        triage_images.append(dict(image_obj))

        triage_state_records[str(image_id)] = {
            "status": example.label_status,
            "bbox": _xyxy_to_xywh(tracker_row["bbox_xyxy"]) if tracker_row is not None else None,
        }

        if example.label_status == "positive" and tracker_row is not None:
            bbox_xywh = _xyxy_to_xywh(tracker_row["bbox_xyxy"])
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [round(v, 6) for v in bbox_xywh],
                    "area": round(float(max(0.0, bbox_xywh[2]) * max(0.0, bbox_xywh[3])), 6),
                    "iscrowd": 0,
                    "score": round(float(tracker_row.get("score", 0.0)), 6),
                    "source": str(tracker_row.get("source", "tracker_seed")),
                    "search_scope": str(tracker_row.get("search_scope", "unknown")),
                }
            )
            ann_id += 1
            summary_counts["seed_annotation_count"] += 1

        manifest_rows.append(
            {
                "image_id": image_id,
                "file_name": str(rel_path),
                "source_clip_id": example.clip_id,
                "source_label": example.label,
                "source_video": str(example.source_video),
                "frame_index": int(example.frame_index),
                "label_status": example.label_status,
                "visibility": example.visibility,
                "mining_role": example.mining_role,
                "annotation_required": bool(example.annotation_required),
                "source_window_ids": list(example.source_window_ids),
                "seed_annotation_available": bool(tracker_row is not None),
                "notes": example.notes,
            }
        )

        summary_counts["image_count"] += 1
        summary_counts[f"{example.label_status}_count"] += 1
        if example.annotation_required:
            summary_counts["annotation_required_count"] += 1
        summary_counts[f"{example.mining_role}_count"] += 1

    for cap in caps.values():
        cap.release()

    categories = [{"id": 1, "name": "sports ball", "supercategory": "sports"}]
    annotations_seed = {
        "info": {
            "description": "Anchor Jan19 tiny-far hard-example mining pack seed labels",
            "generator": "bootstrap_anchor_ball_hard_mining_pack.py",
        },
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": categories,
    }
    triage_coco = {
        "info": {
            "description": "Auto-labeled positive/negative triage for anchor hard-example mining pack",
            "generator": "bootstrap_anchor_ball_hard_mining_pack.py",
            "classification_only": True,
        },
        "images": triage_images,
        "annotations": [],
        "categories": categories,
    }

    (out_dir / "annotations_seed.coco.json").write_text(json.dumps(annotations_seed, indent=2), encoding="utf-8")
    (out_dir / "triage.coco.json").write_text(json.dumps(triage_coco, indent=2), encoding="utf-8")
    (out_dir / "triage_state.json").write_text(
        json.dumps({"records": triage_state_records, "click_box_size": 14}, indent=2), encoding="utf-8"
    )
    (out_dir / "triage_summary.json").write_text(json.dumps(summary_counts, indent=2), encoding="utf-8")

    manifest = {
        "name": out_dir.name,
        "workspace_dir": str(out_dir),
        "review_manifest_paths": [str(path) for path in review_manifest_paths],
        "images_dir": str(images_dir),
        "counts": summary_counts,
        "examples": manifest_rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme = f"""# Anchor Hard-Example Mining Pack

This workspace is the targeted January 19 anchor-pair hard-example pack for the tiny far-side visible-ball failure family.

Counts:
- images: `{summary_counts["image_count"]}`
- positives: `{summary_counts["positive_count"]}`
- negatives: `{summary_counts["negative_count"]}`
- core misses: `{summary_counts["core_miss_count"]}`
- visible context: `{summary_counts["visible_context_count"]}`
- hard negatives: `{summary_counts["hard_negative_count"]}`
- annotation-required positives: `{summary_counts["annotation_required_count"]}`
- tracker seed boxes available: `{summary_counts["seed_annotation_count"]}`

Files:
- `annotations_seed.coco.json`: seed boxes where the tracker already had a candidate
- `triage.coco.json`: auto-classified positive/negative review file
- `triage_state.json`: prefilled review state if you want to open the manual review UI
- `manifest.json`: source provenance and mining roles

Recommended next step:
1. Export reviewed positives/negatives with `export_reviewed_ball_frames.py`
2. Upload only `images/positive` from the export folder to Roboflow
3. Box the ball on visible positives
4. Import the Roboflow zip, merge with the phase1 base dataset, sanitize negatives, and package for Colab
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap the Jan19 anchor hard-example mining pack.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output review-set directory.")
    parser.add_argument(
        "--review-manifest-json",
        action="append",
        default=[],
        help="Miss review manifest path. Repeat to add multiple clips.",
    )
    parser.add_argument(
        "--max-visible-context-per-window",
        type=int,
        default=4,
        help="Maximum visible context frames to keep per miss window.",
    )
    parser.add_argument(
        "--max-negative-context-per-window",
        type=int,
        default=1,
        help="Maximum non-visible hard negatives to keep per miss window.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    review_manifest_paths = (
        [Path(path) for path in args.review_manifest_json]
        if args.review_manifest_json
        else [_review_manifest_path(clip_id) for clip_id in DEFAULT_CLIPS]
    )

    manifest = bootstrap_anchor_ball_hard_mining_pack(
        out_dir=args.out_dir,
        review_manifest_paths=review_manifest_paths,
        max_visible_context_per_window=args.max_visible_context_per_window,
        max_negative_context_per_window=args.max_negative_context_per_window,
    )
    print("== Anchor Hard-Example Mining Pack ==")
    print(
        f"workspace={manifest['workspace_dir']} "
        f"images={manifest['counts']['image_count']} "
        f"positives={manifest['counts']['positive_count']} "
        f"negatives={manifest['counts']['negative_count']}"
    )
    print(f"Saved manifest: {Path(manifest['workspace_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
