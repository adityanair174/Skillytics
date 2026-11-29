from __future__ import annotations

import argparse
import json
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, get_args, get_type_hints

import cv2
import numpy as np

from ..ball_track_manager_v2 import (
    BallTrackConfig,
    BallTrackManagerV2,
    RFDETRRoiBallDetector,
    frames_on_static_spots,
    xyxy_to_xywh,
)
from ..compute_profile import COMPUTE_PROFILES, STANDARD, resolve_compute_profile
from ..field_of_play import load_field_of_play_mask


def _draw_polyline(
    image: np.ndarray,
    points_xy: list[tuple[float, float]],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    if len(points_xy) < 2:
        return image
    pts = np.array(points_xy, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [pts], False, color, thickness, lineType=cv2.LINE_AA)
    return image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-video tiled ball tracker with ball-specific temporal state.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="rfdetr-base")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run-tag", type=str, default="balltrack_v2")
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="Optional JSON file with partial BallTrackConfig overrides.",
    )
    parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a BallTrackConfig field. Can be passed multiple times.",
    )
    parser.add_argument("--no-draw-base-roi", action="store_true")
    parser.add_argument("--no-draw-active-search", action="store_true")
    parser.add_argument("--no-draw-trace", action="store_true")
    parser.add_argument(
        "--no-annotated-video",
        action="store_true",
        help="Skip annotated MP4 writing and emit only JSON artifacts.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Original video frame index to start processing from. Default: 0.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process after --start-frame. Default: full remaining clip.",
    )
    parser.add_argument(
        "--compute-profile",
        choices=list(COMPUTE_PROFILES),
        default=STANDARD,
        help=(
            "standard (default), gpu (traced detector and batched search tiles on an NVIDIA GPU) or gpu-tensorrt "
            "(gpu with TensorRT ball engines, on trial)."
        ),
    )
    parser.add_argument(
        "--field-of-play-mask",
        type=Path,
        default=None,
        help="Mask from research.build_field_of_play_mask; required when the config enables the field-of-play filter.",
    )
    parser.add_argument(
        "--ball-proposer",
        type=Path,
        default=None,
        help="Ball proposer weights (BALL_PROPOSER_2026_11.md); required when the config enables the proposer.",
    )
    parser.add_argument(
        "--log-sweeps",
        action="store_true",
        help="Write the tracker's search log (one JSON line per detector search) as sweep_log_<run-tag>.jsonl.",
    )
    parser.add_argument(
        "--still-guard-mask",
        type=Path,
        default=None,
        help="Mask from research.build_field_of_play_mask with --margin-m static_spot_still_off_pitch_m; required "
        "when the config sets it.",
    )
    return parser


def _coco_image(frame_index: int, width: int, height: int, stem: str) -> Dict[str, Any]:
    return {
        "id": int(frame_index + 1),
        "width": int(width),
        "height": int(height),
        "file_name": f"{stem}_frame_{int(frame_index):06d}.jpg",
        "frame_index": int(frame_index),
    }


def _config_defaults() -> Dict[str, Any]:
    return {field.name: field.default for field in fields(BallTrackConfig)}


def _optional_field_type(key: str) -> Optional[type]:
    """The X of a field declared ``Optional[X]`` (default None), for X a plain scalar type."""
    inner = [t for t in get_args(get_type_hints(BallTrackConfig).get(key)) if t is not type(None)]
    return inner[0] if len(inner) == 1 and inner[0] in (bool, int, float, str) else None


def _coerce_config_value(key: str, raw_value: Any) -> Any:
    defaults = _config_defaults()
    if key not in defaults:
        raise ValueError(f"Unknown BallTrackConfig field: {key}")

    target = defaults[key]
    target_type = type(target)
    if target is None:
        # An Optional field (such as static_spot_still_off_pitch_m): None, or a value of its declared type.
        if raw_value is None or (isinstance(raw_value, str) and raw_value.strip().lower() in {"none", "null"}):
            return None
        declared = _optional_field_type(key)
        if declared is None:
            raise TypeError(f"Unsupported BallTrackConfig field type for {key}: {target_type}")
        target_type = declared

    if isinstance(raw_value, target_type):
        return raw_value

    if target_type is bool:
        if isinstance(raw_value, str):
            lowered = raw_value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        raise ValueError(f"Invalid boolean override for {key}: {raw_value!r}")

    if target_type is int:
        if isinstance(raw_value, bool):
            raise ValueError(f"Invalid integer override for {key}: {raw_value!r}")
        return int(raw_value)

    if target_type is float:
        if isinstance(raw_value, bool):
            raise ValueError(f"Invalid float override for {key}: {raw_value!r}")
        return float(raw_value)

    if target_type is str:
        return str(raw_value)

    raise TypeError(f"Unsupported BallTrackConfig field type for {key}: {target_type}")


def load_ball_track_config(
    config_json: Optional[Path] = None,
    config_overrides: Optional[list[str]] = None,
) -> BallTrackConfig:
    values = _config_defaults()

    if config_json is not None:
        with config_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"Config JSON must contain an object: {config_json}")
        for key, raw_value in payload.items():
            values[key] = _coerce_config_value(str(key), raw_value)

    for override in config_overrides or []:
        if "=" not in override:
            raise ValueError(f"Invalid --config-override '{override}'. Expected KEY=VALUE.")
        key, raw_value = override.split("=", 1)
        values[key] = _coerce_config_value(key, raw_value)

    return BallTrackConfig(**values)


def _ball_proposer(weights, config: BallTrackConfig, width: int, height: int, fps: float, compute_profile):
    """The proposer the config asks for, on the GPU, Apple GPU or CPU, or None when it is off."""
    if not config.proposer_enabled:
        return None
    if weights is None:
        raise ValueError("the config enables the ball proposer: pass --ball-proposer")
    import torch

    from ..ball_proposer import BallProposer

    if compute_profile.gpu_inference:
        device = "cuda"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return BallProposer(
        weights,
        width,
        height,
        device=device,
        half_precision=compute_profile.half_precision,
        frame_step=max(1, int(round(fps / 30.0))),
    )


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.input_video.exists():
        raise FileNotFoundError(f"Input video not found: {args.input_video}")
    if not args.weights.exists():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")
    if args.config_json is not None and not args.config_json.exists():
        raise FileNotFoundError(f"Config JSON not found: {args.config_json}")
    start_frame = max(0, int(getattr(args, "start_frame", 0) or 0))
    max_frames_raw = getattr(args, "max_frames", None)
    max_frames = None if max_frames_raw is None else int(max_frames_raw)
    if max_frames is not None and max_frames <= 0:
        raise ValueError("--max-frames must be positive when provided")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    local_output_path = None if args.no_annotated_video else args.output_dir / f"annotated_{args.run_tag}.mp4"
    local_coco_json_path = args.output_dir / f"detections_coco_{args.run_tag}.json"
    local_meta_json_path = args.output_dir / f"detections_meta_{args.run_tag}.json"

    cap = cv2.VideoCapture(str(args.input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {args.input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    input_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    writer = None
    if local_output_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(local_output_path), fourcc, fps, (frame_width, frame_height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open output video for writing: {local_output_path}")

    config = load_ball_track_config(
        config_json=args.config_json,
        config_overrides=args.config_override,
    )
    mask_path = getattr(args, "field_of_play_mask", None)
    field_of_play = load_field_of_play_mask(mask_path) if mask_path is not None else None
    if field_of_play is not None and field_of_play.inside.shape != (
        int(np.ceil(frame_height / field_of_play.cell_px)),
        int(np.ceil(frame_width / field_of_play.cell_px)),
    ):
        raise ValueError(f"Field-of-play mask {mask_path} was built for a different frame size")
    guard_path = getattr(args, "still_guard_mask", None)
    still_guard = load_field_of_play_mask(guard_path) if guard_path is not None else None
    compute_profile = resolve_compute_profile(getattr(args, "compute_profile", STANDARD))
    detector = RFDETRRoiBallDetector(
        model_name=args.model_name,
        pretrain_weights=str(args.weights),
        gpu_inference=compute_profile.gpu_inference,
        half_precision=compute_profile.half_precision,
        batch_size=compute_profile.ball_tile_batch,
        engine=compute_profile.ball_engine,
    )
    manager = BallTrackManagerV2(
        detector=detector,
        frame_width=frame_width,
        frame_height=frame_height,
        config=config,
        field_of_play=field_of_play,
        batch_tiles=compute_profile.batch_ball_tiles,
        log_sweeps=bool(getattr(args, "log_sweeps", False)),
        proposer=_ball_proposer(
            getattr(args, "ball_proposer", None), config, frame_width, frame_height, fps, compute_profile
        ),
        still_guard=still_guard,
    )

    coco_data = {
        "info": {
            "description": "RF-DETR tiled ball detection with BallTrackManagerV2 (COCO format)",
            "source_video": str(args.input_video),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "ball_model": args.model_name,
            "ball_model_weights": str(args.weights),
        },
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "sports ball", "supercategory": "sports"}],
    }
    next_annotation_id = 1
    processed_frames = 0
    frame_index = start_frame

    while True:
        if max_frames is not None and processed_frames >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break

        image_id = int(frame_index) + 1
        coco_data["images"].append(_coco_image(frame_index, frame_width, frame_height, args.input_video.stem))

        observation, debug = manager.step(frame, frame_index)

        annotated = None
        if writer is not None:
            annotated = frame.copy()
            if not args.no_draw_base_roi:
                bx1, by1, bx2, by2 = [int(v) for v in debug["base_roi_xyxy"]]
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
            if not args.no_draw_active_search and debug.get("active_search_xyxy") is not None:
                sx1, sy1, sx2, sy2 = [int(v) for v in debug["active_search_xyxy"]]
                cv2.rectangle(annotated, (sx1, sy1), (sx2, sy2), (255, 128, 0), 1)

        if observation is not None:
            bbox_xyxy = np.asarray(observation.bbox_xyxy, dtype=np.float32)
            if annotated is not None:
                color = (60, 220, 60) if observation.source == "detection" else (0, 165, 255)
                x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                if not args.no_draw_trace:
                    annotated = _draw_polyline(annotated, observation.trace_xy, color)

                label = (
                    f"B#{observation.track_id} {observation.mode.value} {observation.source} {observation.score:.2f}"
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    lineType=cv2.LINE_AA,
                )

            bbox_xywh = xyxy_to_xywh(bbox_xyxy)
            coco_data["annotations"].append(
                {
                    "id": int(next_annotation_id),
                    "image_id": int(image_id),
                    "category_id": 1,
                    "bbox": [float(v) for v in bbox_xywh],
                    "area": float(max(0.0, bbox_xywh[2]) * max(0.0, bbox_xywh[3])),
                    "iscrowd": 0,
                    "score": float(observation.score),
                    "track_id": int(observation.track_id),
                    "source": observation.source,
                    "search_mode": observation.search_mode,
                    "search_scope": observation.search_scope,
                    "mode": observation.mode.value,
                    "center_xy": [float(v) for v in observation.center_xy],
                    "confirmed": bool(observation.confirmed),
                    "misses": int(observation.misses),
                }
            )
            next_annotation_id += 1

        if writer is not None and annotated is not None:
            writer.write(annotated)
        processed_frames += 1
        frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()

    if config.static_spot_memory_enabled and config.static_spot_retroactive_drop:
        centres = {int(a["image_id"]) - 1: tuple(a["center_xy"]) for a in coco_data["annotations"]}
        dropped = set(frames_on_static_spots(centres, manager.static_spot_history, float(config.static_spot_radius_px)))
        coco_data["annotations"] = [a for a in coco_data["annotations"] if int(a["image_id"]) - 1 not in dropped]
        manager.stats["static_spot_retro_dropped_frames"] = len(dropped)

    with local_coco_json_path.open("w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2)
    if manager.sweep_log is not None:
        with (args.output_dir / f"sweep_log_{args.run_tag}.jsonl").open("w", encoding="utf-8") as f:
            for record in manager.sweep_log:
                f.write(json.dumps(record) + "\n")

    frames_with_ball = len({ann["image_id"] for ann in coco_data["annotations"]})
    frames_with_detection = len(
        {ann["image_id"] for ann in coco_data["annotations"] if ann.get("source") == "detection"}
    )
    frames_with_prediction = len(
        {ann["image_id"] for ann in coco_data["annotations"] if ann.get("source") == "prediction"}
    )

    meta = {
        "input_video": str(args.input_video),
        "annotated_video": str(local_output_path) if local_output_path is not None else "",
        "annotated_video_enabled": bool(local_output_path is not None),
        "coco_json": str(local_coco_json_path),
        "fps": fps,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "input_frame_count": input_frame_count,
        "start_frame": start_frame,
        "max_frames": max_frames,
        "processed_frame_count": len(coco_data["images"]),
        "annotation_count": len(coco_data["annotations"]),
        "frames_with_ball": frames_with_ball,
        "frames_with_detection": frames_with_detection,
        "frames_with_prediction": frames_with_prediction,
        "coverage_ratio": (frames_with_ball / len(coco_data["images"])) if coco_data["images"] else 0.0,
        "manager_stats": manager.stats,
        "static_spots": [
            {"x_px": float(s["x"]), "y_px": float(s["y"]), "first_frame": int(s["first"]), "last_frame": int(s["last"])}
            for s in manager.static_spot_history
        ],
        "config": config.__dict__,
        "compute_profile": compute_profile.to_dict(),
    }
    if manager.proposer is not None:
        meta["ball_proposer"] = {"weights": str(args.ball_proposer), "network_calls": int(manager.proposer.calls)}
    with local_meta_json_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    meta = run(args)
    if meta.get("annotated_video_enabled", True):
        print(f"Saved annotated video: {meta['annotated_video']}")
    else:
        print("Skipped annotated video")
    print(f"Saved COCO JSON: {meta['coco_json']}")
    print(f"Coverage ratio: {meta['coverage_ratio']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
