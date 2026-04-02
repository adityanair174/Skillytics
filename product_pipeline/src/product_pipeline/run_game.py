from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

from .associate_global import associate_global_tracks, build_alignment_plan
from .calibrate_field import load_field_spec, solve_field_calibration
from .detect_track import VideoDetectorTracker
from .distance_metrics import compute_player_metrics_with_quality
from .field_map_export import build_field_map_timeline, export_field_map_overlay
from .io_models import now_utc_iso
from .metric_projection import project_detections_to_field
from .overlay_export import export_global_overlay
from .report_export import export_output_bundle


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "pipeline.default.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Canonical two-camera batch pipeline")

    parser.add_argument("--left-video", type=Path, required=True)
    parser.add_argument("--right-video", type=Path, required=True)
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--right-offset-frames", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--config", type=Path, default=_default_config_path())
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--detection-mode", type=str, choices=["model", "mock"], default=None)
    parser.add_argument("--detection-threshold", type=float, default=None)
    parser.add_argument("--class-filter", type=str, default=None)

    parser.add_argument("--assoc-distance-threshold-m", type=float, default=None)
    parser.add_argument("--assoc-min-matches", type=int, default=None)

    parser.add_argument("--min-step-m", type=float, default=None)
    parser.add_argument("--max-speed-mps", type=float, default=None)
    parser.add_argument("--gap-fill-max-frames", type=int, default=None)
    parser.add_argument("--calibration-rmse-hard-fail-m", type=float, default=None)
    parser.add_argument("--overlay-scale", type=float, default=None)
    parser.add_argument("--field-map-trail-frames", type=int, default=None)
    parser.add_argument("--field-map-pixels-per-meter", type=float, default=None)

    return parser


def _resolve_settings(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    tracker_cfg = cfg.get("tracker", {})
    assoc_cfg = cfg.get("association", {})
    dist_cfg = cfg.get("distance_metrics", {})
    overlay_cfg = cfg.get("overlay", {})
    field_map_cfg = cfg.get("field_map", {})

    class_filter = cfg.get("class_filter", ["person", "sports ball"])
    if args.class_filter:
        class_filter = [part.strip() for part in args.class_filter.split(",") if part.strip()]

    return {
        "model_name": args.model_name or cfg.get("model_name", "rfdetr-large"),
        "detection_mode": args.detection_mode or cfg.get("detection_mode", "model"),
        "detection_threshold": args.detection_threshold
        if args.detection_threshold is not None
        else float(cfg.get("detection_threshold", 0.35)),
        "class_filter": class_filter,
        "tracker_activation_threshold": float(tracker_cfg.get("activation_threshold", 0.5)),
        "tracker_high_conf_threshold": float(tracker_cfg.get("high_conf_threshold", 0.5)),
        "tracker_lost_buffer": int(tracker_cfg.get("lost_buffer", 90)),
        "assoc_distance_threshold_m": args.assoc_distance_threshold_m
        if args.assoc_distance_threshold_m is not None
        else float(assoc_cfg.get("distance_threshold_m", 1.8)),
        "assoc_min_matches": args.assoc_min_matches
        if args.assoc_min_matches is not None
        else int(assoc_cfg.get("min_matches", 3)),
        "min_step_m": args.min_step_m if args.min_step_m is not None else float(dist_cfg.get("min_step_m", 0.03)),
        "max_speed_mps": args.max_speed_mps
        if args.max_speed_mps is not None
        else float(dist_cfg.get("max_speed_mps", 11.0)),
        "gap_fill_max_frames": args.gap_fill_max_frames
        if args.gap_fill_max_frames is not None
        else int(dist_cfg.get("gap_fill_max_frames", 45)),
        "fusion_mode": str(dist_cfg.get("fusion_mode", "confidence_weighted")),
        "calibration_rmse_hard_fail_m": args.calibration_rmse_hard_fail_m
        if args.calibration_rmse_hard_fail_m is not None
        else float(dist_cfg.get("calibration_rmse_hard_fail_m", 0.5)),
        "overlay_scale": args.overlay_scale if args.overlay_scale is not None else float(overlay_cfg.get("scale", 0.6)),
        "field_map_trail_frames": args.field_map_trail_frames
        if args.field_map_trail_frames is not None
        else int(field_map_cfg.get("trail_frames", 30)),
        "field_map_pixels_per_meter": args.field_map_pixels_per_meter
        if args.field_map_pixels_per_meter is not None
        else float(field_map_cfg.get("pixels_per_meter", 28.0)),
    }


def _validate_inputs(args: argparse.Namespace) -> None:
    for path_arg in (args.left_video, args.right_video, args.calibration_points, args.field_spec):
        if not path_arg.exists():
            raise FileNotFoundError(f"Missing required input: {path_arg}")


def _hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor(),
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            info["cuda_device"] = str(torch.cuda.get_device_name(0))
    except Exception:
        info["cuda_available"] = None

    return info


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    _validate_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_yaml(args.config)
    settings = _resolve_settings(args, cfg)

    timings: Dict[str, float] = {}

    t0 = time.time()
    field_spec = load_field_spec(args.field_spec)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    timings["calibration_solve"] = time.time() - t0
    left_rmse = float(calibration["left_camera"]["reprojection_rmse_m"])
    right_rmse = float(calibration["right_camera"]["reprojection_rmse_m"])
    rmse_threshold = float(settings["calibration_rmse_hard_fail_m"])
    if left_rmse > rmse_threshold or right_rmse > rmse_threshold:
        raise ValueError(
            "Calibration quality gate failed: "
            f"left_rmse_m={left_rmse:.4f}, right_rmse_m={right_rmse:.4f}, "
            f"threshold_m={rmse_threshold:.4f}."
        )

    t0 = time.time()
    detector = VideoDetectorTracker(
        model_name=settings["model_name"],
        detection_threshold=settings["detection_threshold"],
        class_filter=settings["class_filter"],
        tracker_activation_threshold=settings["tracker_activation_threshold"],
        tracker_high_conf_threshold=settings["tracker_high_conf_threshold"],
        tracker_lost_buffer=settings["tracker_lost_buffer"],
        detection_mode=settings["detection_mode"],
    )
    left_detections = detector.process_video(args.left_video, "left")
    right_detections = detector.process_video(args.right_video, "right")
    timings["detect_track"] = time.time() - t0

    t0 = time.time()
    left_h = np.asarray(calibration["left_camera"]["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(calibration["right_camera"]["homography_img_to_field"], dtype=np.float64)
    project_detections_to_field(left_detections, left_h, field_spec, clamp=True)
    project_detections_to_field(right_detections, right_h, field_spec, clamp=True)
    timings["project_field"] = time.time() - t0

    t0 = time.time()
    alignment = build_alignment_plan(
        left_frame_count=len(left_detections.get("frames", [])),
        right_frame_count=len(right_detections.get("frames", [])),
        right_offset_frames=args.right_offset_frames,
    )
    association = associate_global_tracks(
        left_detections=left_detections,
        right_detections=right_detections,
        alignment=alignment,
        distance_threshold_m=settings["assoc_distance_threshold_m"],
        min_matches=settings["assoc_min_matches"],
    )
    timings["associate_global"] = time.time() - t0

    t0 = time.time()
    fps = float(left_detections.get("video_meta", {}).get("fps", 30.0) or 30.0)
    player_metrics, distance_quality = compute_player_metrics_with_quality(
        timeline=association["timeline"],
        global_track_map=association["global_track_map"],
        fps=fps,
        min_step_m=settings["min_step_m"],
        max_speed_mps=settings["max_speed_mps"],
        gap_fill_max_frames=settings["gap_fill_max_frames"],
        fusion_mode=settings["fusion_mode"],
        camera_rmse_m={"left": left_rmse, "right": right_rmse},
    )
    timings["distance_metrics"] = time.time() - t0

    t0 = time.time()
    overlay_path = args.output_dir / "global_overlay.mp4"
    overlay_info = export_global_overlay(
        left_video=args.left_video,
        right_video=args.right_video,
        left_detections=left_detections,
        right_detections=right_detections,
        alignment=alignment,
        out_path=overlay_path,
        scale=settings["overlay_scale"],
    )
    timings["overlay_export"] = time.time() - t0

    t0 = time.time()
    field_map_timeline = build_field_map_timeline(
        global_timeline=association["timeline"],
        camera_rmse_m={"left": left_rmse, "right": right_rmse},
    )
    field_map_overlay_path = args.output_dir / "field_map_overlay.mp4"
    field_map_info = export_field_map_overlay(
        field_map_timeline=field_map_timeline,
        field_spec=field_spec,
        out_path=field_map_overlay_path,
        fps=fps,
        trail_frames=int(settings["field_map_trail_frames"]),
        pixels_per_meter=float(settings["field_map_pixels_per_meter"]),
    )
    timings["field_map_export"] = time.time() - t0

    manifest = {
        "created_at_utc": now_utc_iso(),
        "inputs": {
            "left_video": str(args.left_video),
            "right_video": str(args.right_video),
            "calibration_points": str(args.calibration_points),
            "field_spec": str(args.field_spec),
            "right_offset_frames": int(args.right_offset_frames),
        },
        "settings": settings,
        "field": calibration["field"],
        "alignment": alignment.to_dict(),
        "counts": {
            "left_frames": len(left_detections.get("frames", [])),
            "right_frames": len(right_detections.get("frames", [])),
            "aligned_frames": alignment.aligned_frames,
            "global_player_ids": len(association["global_track_map"]),
            "player_metrics_rows": len(player_metrics),
        },
        "overlay": overlay_info,
        "field_map": field_map_info,
        "distance_quality": {
            "calibration_gate_passed": True,
            "left_rmse_m": left_rmse,
            "right_rmse_m": right_rmse,
            "rmse_threshold_m": rmse_threshold,
            "gap_fill_max_frames": int(settings["gap_fill_max_frames"]),
            "interpolated_points_total": int(distance_quality["interpolated_points_total"]),
            "segments_split_count": int(distance_quality["segments_split_count"]),
            "distance_clamp_events_total": int(distance_quality["distance_clamp_events_total"]),
        },
        "timings_s": timings,
        "hardware": _hardware_info(),
    }

    export_output_bundle(
        output_dir=args.output_dir,
        left_detections=left_detections,
        right_detections=right_detections,
        global_track_map=association["global_track_map"],
        global_timeline=association["timeline"],
        player_metrics=player_metrics,
        field_map_timeline=field_map_timeline,
        field_map_overlay_path=field_map_overlay_path,
        manifest=manifest,
    )

    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    manifest = run_pipeline(args)
    print(json.dumps({"status": "ok", "output_dir": str(args.output_dir), "counts": manifest["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
