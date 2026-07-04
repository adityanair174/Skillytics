from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from product_pipeline.evaluate_player_tracking_global_identity_gt_pack import _visible_players
from product_pipeline.evaluate_player_tracking_gt import (
    SUPPORTED_PREDICTION_ID_FIELDS,
    _filter_ignored_predictions,
    _load_detection_frames,
    _load_gt_frames,
    _match_frame,
    _safe_int,
)
from product_pipeline.evaluate_player_tracking_gt_pack import _load_manifest
from product_pipeline.export_player_tracking_failure_review import (
    _bbox_list,
    _draw_box,
    _open_video,
    _read_frame,
    _resolve_path,
    _resolve_video_path,
    _with_banner,
)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(row.get(key)) if isinstance(row.get(key), (dict, list)) else row.get(key)
                    for key in fieldnames
                }
            )


def _prediction_by_identity(
    predictions: Sequence[Dict[str, Any]],
    *,
    pred_track_id: int,
    pred_local_track_id: int,
    prediction_id_field: str,
) -> Optional[Dict[str, Any]]:
    for pred in predictions:
        if _safe_int(pred.get("local_track_id"), -1) == int(pred_local_track_id):
            return pred
    for pred in predictions:
        if _safe_int(pred.get(prediction_id_field), -1) == int(pred_track_id):
            return pred
    return None


def _collect_matches(
    *,
    manifest_json: Path,
    repo_root: Path,
    iou_threshold: float,
    score_min: Optional[float],
    ignore_overlap_threshold: float,
    prediction_id_field: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    if prediction_id_field not in SUPPORTED_PREDICTION_ID_FIELDS:
        raise ValueError(
            f"Unsupported prediction_id_field={prediction_id_field!r}. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_PREDICTION_ID_FIELDS))}"
        )
    manifest = _load_manifest(manifest_json)
    manifest_dir = manifest_json.parent
    clips_by_id: Dict[str, Dict[str, Any]] = {}
    observations: List[Dict[str, Any]] = []
    for clip_order, clip in enumerate(manifest.get("clips", [])):
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", f"clip_{clip_order}"))
        camera = str(clip.get("camera", "unknown"))
        detections_json = _resolve_path(
            clip.get("detections_json"),
            repo_root=repo_root,
            base_dir=manifest_dir,
        )
        gt_json = _resolve_path(clip.get("gt_json"), repo_root=repo_root, base_dir=manifest_dir)
        if not detections_json.exists() or not gt_json.exists():
            continue
        detections_by_frame, video_meta = _load_detection_frames(
            detections_json,
            score_min=clip.get("score_min", score_min),
        )
        gt_frames, gt_metadata = _load_gt_frames(gt_json)
        metadata = {"video_meta": video_meta, "gt_metadata": gt_metadata}
        video_path = _resolve_video_path(
            clip=clip,
            metadata=metadata,
            repo_root=repo_root,
            manifest_dir=manifest_dir,
        )
        clips_by_id[clip_id] = {
            "clip": clip,
            "clip_order": int(clip_order),
            "camera": camera,
            "detections_json": detections_json,
            "gt_json": gt_json,
            "video_path": video_path,
            "detections_by_frame": detections_by_frame,
            "gt_frames": gt_frames,
        }
        for frame in sorted(gt_frames.values(), key=lambda row: int(row["frame_index"])):
            if str(frame.get("status")) != "labeled":
                continue
            frame_index = int(frame["frame_index"])
            gt_players = _visible_players(frame)
            predictions = list(detections_by_frame.get(frame_index, []))
            predictions, _ignored = _filter_ignored_predictions(
                predictions,
                list(frame.get("ignore_regions_xyxy", [])),
                ignore_overlap_threshold=float(clip.get("ignore_overlap_threshold", ignore_overlap_threshold)),
            )
            matches, _missed, _false_positives = _match_frame(
                gt_players,
                predictions,
                iou_threshold=float(clip.get("iou_threshold", iou_threshold)),
                prediction_id_field=str(clip.get("prediction_id_field", prediction_id_field)),
            )
            for match in matches:
                pred = _prediction_by_identity(
                    predictions,
                    pred_track_id=int(match["pred_track_id"]),
                    pred_local_track_id=int(match.get("pred_local_track_id", -1)),
                    prediction_id_field=prediction_id_field,
                )
                gt_player = next(
                    (
                        player
                        for player in gt_players
                        if str(player.get("gt_id")) == str(match["gt_id"])
                    ),
                    None,
                )
                observations.append(
                    {
                        "clip_id": clip_id,
                        "clip_order": int(clip_order),
                        "camera": camera,
                        "frame_index": frame_index,
                        "sequence_index": int(frame_index * max(1, len(manifest.get("clips", []))) + clip_order),
                        "gt_id": str(match["gt_id"]),
                        "pred_track_id": int(match["pred_track_id"]),
                        "pred_local_track_id": int(match.get("pred_local_track_id", -1)),
                        "pred_global_player_id": match.get("pred_global_player_id"),
                        "iou": float(match.get("iou", 0.0)),
                        "score": float(match.get("score", 0.0)),
                        "gt_bbox_xyxy": _bbox_list(gt_player["bbox_xyxy"]) if gt_player else None,
                        "pred_bbox_xyxy": _bbox_list(pred["bbox_xyxy"]) if pred else None,
                    }
                )
    return observations, clips_by_id


def _conflict_rows(observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for obs in observations:
        grouped.setdefault((str(obs["gt_id"]), int(obs["frame_index"])), []).append(obs)
    rows: List[Dict[str, Any]] = []
    for (gt_id, frame_index), obs_rows in sorted(grouped.items()):
        cameras = sorted({str(row["camera"]) for row in obs_rows})
        pred_ids = sorted({int(row["pred_track_id"]) for row in obs_rows if int(row["pred_track_id"]) >= 0})
        if len(cameras) < 2 or len(pred_ids) <= 1:
            continue
        rows.append(
            {
                "gt_id": gt_id,
                "frame_index": int(frame_index),
                "camera_count": int(len(cameras)),
                "prediction_ids": pred_ids,
                "clip_ids": sorted({str(row["clip_id"]) for row in obs_rows}),
                "observations": sorted(obs_rows, key=lambda row: (str(row["camera"]), str(row["clip_id"]))),
            }
        )
    return rows


def _switch_rows(observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_gt: Dict[str, List[Dict[str, Any]]] = {}
    for obs in observations:
        if int(obs.get("pred_track_id", -1)) < 0:
            continue
        by_gt.setdefault(str(obs["gt_id"]), []).append(obs)
    rows: List[Dict[str, Any]] = []
    for gt_id, obs_rows in sorted(by_gt.items()):
        previous: Optional[Dict[str, Any]] = None
        for obs in sorted(obs_rows, key=lambda row: (int(row["sequence_index"]), str(row["camera"]))):
            if previous is not None and int(previous["pred_track_id"]) != int(obs["pred_track_id"]):
                rows.append(
                    {
                        "gt_id": gt_id,
                        "previous_frame_index": int(previous["frame_index"]),
                        "frame_index": int(obs["frame_index"]),
                        "previous_clip_id": str(previous["clip_id"]),
                        "clip_id": str(obs["clip_id"]),
                        "previous_camera": str(previous["camera"]),
                        "camera": str(obs["camera"]),
                        "previous_pred_track_id": int(previous["pred_track_id"]),
                        "new_pred_track_id": int(obs["pred_track_id"]),
                        "previous_iou": float(previous["iou"]),
                        "iou": float(obs["iou"]),
                    }
                )
            previous = obs
    return rows


def _fit_width(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w == int(width):
        return image
    scale = float(width) / max(float(w), 1.0)
    return cv2.resize(image, (int(width), max(1, int(round(h * scale)))))


def _render_conflict_frames(
    *,
    conflicts: Sequence[Dict[str, Any]],
    clips_by_id: Dict[str, Dict[str, Any]],
    out_dir: Path,
    max_frames: int,
) -> List[Dict[str, Any]]:
    if max_frames <= 0:
        return []
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    caps: Dict[str, cv2.VideoCapture] = {}
    exported: List[Dict[str, Any]] = []
    try:
        for conflict in conflicts[: int(max_frames)]:
            panels: List[np.ndarray] = []
            for obs in conflict["observations"]:
                clip_id = str(obs["clip_id"])
                clip_info = clips_by_id.get(clip_id)
                if clip_info is None:
                    continue
                video_path = Path(clip_info.get("video_path", ""))
                if not video_path.is_file():
                    continue
                if clip_id not in caps:
                    caps[clip_id] = _open_video(video_path)
                image = _read_frame(caps[clip_id], int(obs["frame_index"]), video_path)
                if obs.get("gt_bbox_xyxy"):
                    _draw_box(image, obs["gt_bbox_xyxy"], f"GT {obs['gt_id']}", (255, 170, 0))
                if obs.get("pred_bbox_xyxy"):
                    _draw_box(
                        image,
                        obs["pred_bbox_xyxy"],
                        f"GID {obs['pred_track_id']} L{obs['pred_local_track_id']}",
                        (60, 220, 80),
                    )
                panel = _with_banner(
                    image,
                    [
                        f"{obs['camera']} {clip_id} f{obs['frame_index']}",
                        (
                            f"GT {obs['gt_id']} -> pred {obs['pred_track_id']} "
                            f"iou={float(obs['iou']):.2f} score={float(obs['score']):.2f}"
                        ),
                    ],
                )
                panels.append(_fit_width(panel, 960))
            if not panels:
                continue
            min_h = min(panel.shape[0] for panel in panels)
            panels = [panel[:min_h, :, :] for panel in panels]
            composite = np.hstack(panels)
            image_path = frames_dir / f"f{int(conflict['frame_index']):06d}_{conflict['gt_id']}_global_conflict.jpg"
            if not cv2.imwrite(str(image_path), composite, [int(cv2.IMWRITE_JPEG_QUALITY), 94]):
                raise IOError(f"Could not write conflict review frame: {image_path}")
            exported.append(
                {
                    "gt_id": str(conflict["gt_id"]),
                    "frame_index": int(conflict["frame_index"]),
                    "image_path": str(image_path),
                }
            )
    finally:
        for cap in caps.values():
            cap.release()
    return exported


def export_global_identity_review(
    *,
    manifest_json: Path,
    out_dir: Path,
    repo_root: Path,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    prediction_id_field: str = "global_player_id",
    top_frames: int = 20,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    observations, clips_by_id = _collect_matches(
        manifest_json=manifest_json,
        repo_root=repo_root,
        iou_threshold=float(iou_threshold),
        score_min=score_min,
        ignore_overlap_threshold=float(ignore_overlap_threshold),
        prediction_id_field=prediction_id_field,
    )
    conflicts = _conflict_rows(observations)
    switches = _switch_rows(observations)
    conflicts.sort(
        key=lambda row: (
            -int(row["camera_count"]),
            -len(row["prediction_ids"]),
            str(row["gt_id"]),
            int(row["frame_index"]),
        )
    )
    review_frames = _render_conflict_frames(
        conflicts=conflicts,
        clips_by_id=clips_by_id,
        out_dir=out_dir,
        max_frames=int(top_frames),
    )

    _write_csv(
        out_dir / "cross_camera_conflicts.csv",
        conflicts,
        ["gt_id", "frame_index", "camera_count", "prediction_ids", "clip_ids", "observations"],
    )
    _write_csv(
        out_dir / "global_id_switches.csv",
        switches,
        [
            "gt_id",
            "previous_frame_index",
            "frame_index",
            "previous_clip_id",
            "clip_id",
            "previous_camera",
            "camera",
            "previous_pred_track_id",
            "new_pred_track_id",
            "previous_iou",
            "iou",
        ],
    )
    summary = {
        "manifest_json": str(manifest_json),
        "out_dir": str(out_dir),
        "prediction_id_field": str(prediction_id_field),
        "observation_count": int(len(observations)),
        "cross_camera_conflict_count": int(len(conflicts)),
        "global_id_switch_count": int(len(switches)),
        "csv_paths": {
            "cross_camera_conflicts": str(out_dir / "cross_camera_conflicts.csv"),
            "global_id_switches": str(out_dir / "global_id_switches.csv"),
        },
        "review_frames": review_frames,
        "top_conflicts": conflicts[:20],
    }
    (out_dir / "global_identity_review_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export global player identity conflict review artifacts.")
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-min", type=float, default=None)
    parser.add_argument("--ignore-overlap-threshold", type=float, default=0.5)
    parser.add_argument(
        "--prediction-id-field",
        choices=sorted(SUPPORTED_PREDICTION_ID_FIELDS),
        default="global_player_id",
    )
    parser.add_argument("--top-frames", type=int, default=20)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = export_global_identity_review(
        manifest_json=args.manifest_json,
        out_dir=args.out_dir,
        repo_root=args.repo_root,
        iou_threshold=float(args.iou_threshold),
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        prediction_id_field=str(args.prediction_id_field),
        top_frames=int(args.top_frames),
    )
    print("== Player Tracking Global Identity Review ==")
    print(f"conflicts={summary['cross_camera_conflict_count']}")
    print(f"switches={summary['global_id_switch_count']}")
    print(f"review_frames={len(summary['review_frames'])}")
    print(f"Saved summary: {Path(summary['out_dir']) / 'global_identity_review_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
