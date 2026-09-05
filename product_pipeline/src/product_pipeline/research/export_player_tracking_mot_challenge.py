from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from product_pipeline.evaluate_player_tracking_gt import (
    _filter_ignored_predictions,
    _load_detection_frames,
    _load_gt_frames,
    _safe_float,
    _safe_int,
)


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip()).strip("_")
    return normalized or "tracker"


def _mot_bbox(bbox: Any) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def _format_float(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def _mot_line(values: Sequence[Any]) -> str:
    return ",".join(str(value) for value in values)


class _DenseIdMapper:
    def __init__(self) -> None:
        self.raw_to_dense: Dict[str, int] = {}
        self.synthetic_count = 0

    def get(self, raw_value: Any, *, frame_number: int, row_index: int) -> int:
        raw_key = str(raw_value).strip()
        if raw_value is None or raw_key in {"", "-1", "None", "none", "null"}:
            raw_key = f"synthetic:{frame_number}:{row_index}"
            self.synthetic_count += 1
        if raw_key not in self.raw_to_dense:
            self.raw_to_dense[raw_key] = len(self.raw_to_dense) + 1
        return self.raw_to_dense[raw_key]


def _labeled_frames(gt_frames: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        frame
        for frame in sorted(gt_frames.values(), key=lambda row: int(row["frame_index"]))
        if str(frame.get("status", "labeled")) == "labeled"
    ]


def _frame_number_map(labeled_frames: Sequence[Dict[str, Any]], mode: str) -> Dict[int, int]:
    if mode == "dense":
        return {int(frame["frame_index"]): idx + 1 for idx, frame in enumerate(labeled_frames)}
    if mode == "original":
        return {int(frame["frame_index"]): int(frame["frame_index"]) + 1 for frame in labeled_frames}
    raise ValueError(f"Unknown frame number mode '{mode}'. Expected 'original' or 'dense'.")


def _dimensions(
    *,
    video_meta: Dict[str, Any],
    gt_frames: Sequence[Dict[str, Any]],
    predictions_by_frame: Dict[int, List[Dict[str, Any]]],
) -> Tuple[int, int]:
    width = _safe_int(video_meta.get("width"), 0)
    height = _safe_int(video_meta.get("height"), 0)
    if width > 0 and height > 0:
        return width, height

    max_x = 0.0
    max_y = 0.0
    for frame in gt_frames:
        for player in frame.get("players", []):
            if not isinstance(player, dict) or player.get("bbox_xyxy") is None:
                continue
            _x, _y, w, h = _mot_bbox(player["bbox_xyxy"])
            max_x = max(max_x, float(player["bbox_xyxy"][0]) + w)
            max_y = max(max_y, float(player["bbox_xyxy"][1]) + h)

        frame_index = int(frame["frame_index"])
        for pred in predictions_by_frame.get(frame_index, []):
            if pred.get("bbox_xyxy") is None:
                continue
            _x, _y, w, h = _mot_bbox(pred["bbox_xyxy"])
            max_x = max(max_x, float(pred["bbox_xyxy"][0]) + w)
            max_y = max(max_y, float(pred["bbox_xyxy"][1]) + h)

    return max(0, int(round(max_x))), max(0, int(round(max_y)))


def _write_seqinfo(
    *,
    path: Path,
    clip_id: str,
    fps: float,
    seq_length: int,
    width: int,
    height: int,
) -> None:
    payload = "\n".join(
        [
            "[Sequence]",
            f"name={clip_id}",
            "imDir=img1",
            f"frameRate={_format_float(fps)}",
            f"seqLength={int(seq_length)}",
            f"imWidth={int(width)}",
            f"imHeight={int(height)}",
            "imExt=.jpg",
            "",
        ]
    )
    path.write_text(payload, encoding="utf-8")


def _prediction_id(raw_track: Dict[str, Any], field: str) -> Any:
    if field == "global_player_id":
        return raw_track.get("global_player_id")
    if field == "local_track_id":
        return raw_track.get("local_track_id")
    raise ValueError(f"Unknown prediction ID field '{field}'.")


def export_clip_mot_challenge(
    *,
    clip_id: str,
    detections_json: Path,
    gt_json: Path,
    out_dir: Path,
    candidate_id: str,
    frame_number_mode: str = "original",
    prediction_id_field: str = "local_track_id",
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
) -> Dict[str, Any]:
    predictions_by_frame, video_meta = _load_detection_frames(detections_json, score_min=score_min)
    gt_frames, gt_metadata = _load_gt_frames(gt_json)
    labeled = _labeled_frames(gt_frames)
    frame_map = _frame_number_map(labeled, frame_number_mode)
    fps = _safe_float(video_meta.get("fps"), _safe_float(gt_metadata.get("fps"), 30.0))

    candidate_slug = _slug(candidate_id)
    gt_root = out_dir / "gt" / clip_id
    gt_dir = gt_root / "gt"
    det_dir = gt_root / "det"
    tracker_dir = out_dir / "trackers" / candidate_slug / "data"
    gt_dir.mkdir(parents=True, exist_ok=True)
    det_dir.mkdir(parents=True, exist_ok=True)
    tracker_dir.mkdir(parents=True, exist_ok=True)

    gt_id_mapper = _DenseIdMapper()
    pred_id_mapper = _DenseIdMapper()
    gt_lines: List[str] = []
    det_lines: List[str] = []
    tracker_lines: List[str] = []
    visible_gt_count = 0
    exported_prediction_count = 0
    ignored_prediction_count = 0

    for frame in labeled:
        frame_index = int(frame["frame_index"])
        frame_number = int(frame_map[frame_index])
        players = list(frame.get("players", []))
        for player in players:
            if str(player.get("visibility")) != "visible" or bool(player.get("ignore", False)):
                continue
            bbox = player.get("bbox_xyxy")
            if bbox is None:
                continue
            visible_gt_count += 1
            gt_id = gt_id_mapper.get(player.get("gt_id"), frame_number=frame_number, row_index=visible_gt_count)
            x, y, w, h = _mot_bbox(bbox)
            gt_lines.append(
                _mot_line(
                    [
                        frame_number,
                        gt_id,
                        _format_float(x),
                        _format_float(y),
                        _format_float(w),
                        _format_float(h),
                        1,
                        1,
                        1,
                    ]
                )
            )

        predictions = list(predictions_by_frame.get(frame_index, []))
        predictions, ignored_count = _filter_ignored_predictions(
            predictions,
            list(frame.get("ignore_regions_xyxy", [])),
            ignore_overlap_threshold=float(ignore_overlap_threshold),
        )
        ignored_prediction_count += int(ignored_count)
        for row_index, prediction in enumerate(predictions, start=1):
            bbox = prediction.get("bbox_xyxy")
            if bbox is None:
                continue
            raw_id = _prediction_id(prediction, prediction_id_field)
            pred_id = pred_id_mapper.get(raw_id, frame_number=frame_number, row_index=row_index)
            score = _safe_float(prediction.get("score"), 0.0)
            x, y, w, h = _mot_bbox(bbox)
            det_lines.append(
                _mot_line(
                    [
                        frame_number,
                        -1,
                        _format_float(x),
                        _format_float(y),
                        _format_float(w),
                        _format_float(h),
                        _format_float(score),
                        -1,
                        -1,
                        -1,
                    ]
                )
            )
            tracker_lines.append(
                _mot_line(
                    [
                        frame_number,
                        pred_id,
                        _format_float(x),
                        _format_float(y),
                        _format_float(w),
                        _format_float(h),
                        _format_float(score),
                        -1,
                        -1,
                        -1,
                    ]
                )
            )
            exported_prediction_count += 1

    seq_length = max(frame_map.values(), default=0)
    width, height = _dimensions(
        video_meta=video_meta,
        gt_frames=labeled,
        predictions_by_frame=predictions_by_frame,
    )
    seqinfo_path = gt_root / "seqinfo.ini"
    _write_seqinfo(
        path=seqinfo_path,
        clip_id=clip_id,
        fps=fps,
        seq_length=seq_length,
        width=width,
        height=height,
    )

    gt_txt = gt_dir / "gt.txt"
    det_txt = det_dir / "det.txt"
    tracker_txt = tracker_dir / f"{clip_id}.txt"
    gt_txt.write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""), encoding="utf-8")
    det_txt.write_text("\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8")
    tracker_txt.write_text("\n".join(tracker_lines) + ("\n" if tracker_lines else ""), encoding="utf-8")

    status = "exported" if labeled and visible_gt_count > 0 else "pending_labels"
    return {
        "clip_id": clip_id,
        "status": status,
        "detections_json": str(detections_json),
        "gt_json": str(gt_json),
        "frame_number_mode": frame_number_mode,
        "prediction_id_field": prediction_id_field,
        "labeled_frame_count": int(len(labeled)),
        "visible_gt_count": int(visible_gt_count),
        "tracker_prediction_count": int(exported_prediction_count),
        "ignored_prediction_count": int(ignored_prediction_count),
        "synthetic_prediction_id_count": int(pred_id_mapper.synthetic_count),
        "gt_id_map": gt_id_mapper.raw_to_dense,
        "prediction_id_map": pred_id_mapper.raw_to_dense,
        "paths": {
            "seqinfo_ini": str(seqinfo_path),
            "gt_txt": str(gt_txt),
            "det_txt": str(det_txt),
            "tracker_txt": str(tracker_txt),
        },
    }


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    clips = payload.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {path}")
    return payload


def _write_seqmap(path: Path, clip_ids: Sequence[str]) -> None:
    lines = ["name", *[str(clip_id) for clip_id in clip_ids]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_pack_mot_challenge(
    *,
    manifest_json: Path,
    out_dir: Path,
    candidate_id: Optional[str] = None,
    frame_number_mode: str = "original",
    prediction_id_field: str = "local_track_id",
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    benchmark_set = str(manifest.get("benchmark_set", "player_tracking_v1"))
    candidate = _slug(candidate_id or str(manifest.get("candidate_id", "candidate")))
    clips = manifest.get("clips", [])
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_summaries: List[Dict[str, Any]] = []
    exported_clip_ids: List[str] = []
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        clip_id = str(clip.get("clip_id", "unknown"))
        detections_json = Path(str(clip.get("detections_json", "")))
        gt_json = Path(str(clip.get("gt_json", "")))
        if not detections_json.exists():
            clip_summaries.append(
                {
                    "clip_id": clip_id,
                    "status": "missing_detections_json",
                    "detections_json": str(detections_json),
                    "gt_json": str(gt_json),
                }
            )
            continue
        if not gt_json.exists():
            clip_summaries.append(
                {
                    "clip_id": clip_id,
                    "status": "missing_gt_json",
                    "detections_json": str(detections_json),
                    "gt_json": str(gt_json),
                }
            )
            continue

        summary = export_clip_mot_challenge(
            clip_id=clip_id,
            detections_json=detections_json,
            gt_json=gt_json,
            out_dir=out_dir,
            candidate_id=candidate,
            frame_number_mode=frame_number_mode,
            prediction_id_field=prediction_id_field,
            score_min=clip.get("score_min", score_min),
            ignore_overlap_threshold=float(clip.get("ignore_overlap_threshold", ignore_overlap_threshold)),
        )
        clip_summaries.append(summary)
        if summary["status"] == "exported":
            exported_clip_ids.append(clip_id)

    seqmap_path = out_dir / "seqmaps" / f"{benchmark_set}.txt"
    _write_seqmap(seqmap_path, exported_clip_ids)
    summary = {
        "manifest_json": str(manifest_json),
        "benchmark_set": benchmark_set,
        "candidate_id": candidate,
        "frame_number_mode": frame_number_mode,
        "prediction_id_field": prediction_id_field,
        "score_min": float(score_min) if score_min is not None else None,
        "ignore_overlap_threshold": float(ignore_overlap_threshold),
        "out_dir": str(out_dir),
        "gt_folder": str(out_dir / "gt"),
        "trackers_folder": str(out_dir / "trackers"),
        "seqmap_file": str(seqmap_path),
        "exported_clip_count": int(len(exported_clip_ids)),
        "clip_count_total": int(len(clip_summaries)),
        "clips": clip_summaries,
        "notes": {
            "scope": "MOTChallenge-style export filtered to labeled player GT frames.",
            "gt_format": "frame,id,x,y,w,h,mark,class,visibility",
            "tracker_format": "frame,id,x,y,w,h,score,-1,-1,-1",
        },
    }
    summary_path = out_dir / "mot_challenge_export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export player GT packs to MOTChallenge-style files.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest-json", type=Path, help="Player GT pack manifest JSON path.")
    group.add_argument("--gt-json", type=Path, help="Single player GT JSON path.")
    parser.add_argument("--detections-json", type=Path, default=None, help="Required with --gt-json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output root for MOTChallenge-style files.")
    parser.add_argument("--candidate-id", default=None, help="Tracker/candidate name for tracker result directory.")
    parser.add_argument("--clip-id", default=None, help="Clip ID for single --gt-json export.")
    parser.add_argument(
        "--frame-number-mode",
        choices=["original", "dense"],
        default="original",
        help="Use original frame_index+1 or dense 1..N numbering over labeled frames.",
    )
    parser.add_argument(
        "--prediction-id-field",
        choices=["local_track_id", "global_player_id"],
        default="local_track_id",
        help="Prediction identity field to export as the tracker ID.",
    )
    parser.add_argument("--score-min", type=float, default=None, help="Optional prediction score floor.")
    parser.add_argument(
        "--ignore-overlap-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for suppressing predictions inside ignore regions.",
    )
    return parser


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== Player Tracking MOTChallenge Export ==")
    print(
        f"clips_total={summary['clip_count_total']} "
        f"exported={summary['exported_clip_count']} "
        f"candidate_id={summary['candidate_id']}"
    )
    print(f"gt_folder={summary['gt_folder']}")
    print(f"trackers_folder={summary['trackers_folder']}")
    print(f"seqmap_file={summary['seqmap_file']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.manifest_json is not None:
        if not args.manifest_json.exists():
            raise FileNotFoundError(f"Manifest JSON not found: {args.manifest_json}")
        summary = export_pack_mot_challenge(
            manifest_json=args.manifest_json,
            out_dir=args.out_dir,
            candidate_id=args.candidate_id,
            frame_number_mode=args.frame_number_mode,
            prediction_id_field=args.prediction_id_field,
            score_min=args.score_min,
            ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        )
        _print_summary(summary)
        return 0

    if args.gt_json is None or not args.gt_json.exists():
        raise FileNotFoundError(f"GT JSON not found: {args.gt_json}")
    if args.detections_json is None or not args.detections_json.exists():
        raise FileNotFoundError(f"Detections JSON not found: {args.detections_json}")

    candidate_id = _slug(args.candidate_id or "candidate")
    clip_id = str(args.clip_id or args.gt_json.stem.replace(".gt", ""))
    clip_summary = export_clip_mot_challenge(
        clip_id=clip_id,
        detections_json=args.detections_json,
        gt_json=args.gt_json,
        out_dir=args.out_dir,
        candidate_id=candidate_id,
        frame_number_mode=args.frame_number_mode,
        prediction_id_field=args.prediction_id_field,
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
    )
    seqmap_path = args.out_dir / "seqmaps" / f"{clip_id}.txt"
    _write_seqmap(seqmap_path, [clip_id] if clip_summary["status"] == "exported" else [])
    summary = {
        "manifest_json": "",
        "benchmark_set": clip_id,
        "candidate_id": candidate_id,
        "frame_number_mode": args.frame_number_mode,
        "prediction_id_field": args.prediction_id_field,
        "score_min": float(args.score_min) if args.score_min is not None else None,
        "ignore_overlap_threshold": float(args.ignore_overlap_threshold),
        "out_dir": str(args.out_dir),
        "gt_folder": str(args.out_dir / "gt"),
        "trackers_folder": str(args.out_dir / "trackers"),
        "seqmap_file": str(seqmap_path),
        "exported_clip_count": 1 if clip_summary["status"] == "exported" else 0,
        "clip_count_total": 1,
        "clips": [clip_summary],
    }
    summary_path = args.out_dir / "mot_challenge_export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
