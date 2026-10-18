from __future__ import annotations

import argparse
import json
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from ..ball_track_manager_v2 import (
    BallTrackConfig,
    BallTrackManagerV2,
    RFDETRRoiBallDetector,
    frames_on_static_spots,
    xyxy_to_xywh,
)
from ..ball_tracking import load_static_spots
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
        "--seed-static-spots",
        type=Path,
        default=None,
        help=(
            "JSON of static spots learned elsewhere (ball_tracking.load_static_spots), known to the tracker from "
            "the first frame: the hand-over trial of BALL_WARMUP_SPOTS_2026_10.md. Needs the static-spot memory."
        ),
    )
    parser.add_argument(
        "--warm-up-pitch-guard-mask",
        type=Path,
        default=None,
        help=(
            "Mask of the pitch and a margin (research.build_field_of_play_mask --margin-m 0.5): spots handed over "
            "inside it are not taken, so a ball resting on the pitch is not hidden (BALL_WARMUP_SPOTS_2026_10.md)."
        ),
    )
    parser.add_argument(
        "--warm-up-confirm-frames",
        type=int,
        default=None,
        help=(
            "Spots handed over are only watched over this many tracked frames: released if their sightings "
            "wander past the static-spot rule's 6 px, confirmed if not (BALL_WARMUP_SPOTS_2026_10.md)."
        ),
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


def _coerce_config_value(key: str, raw_value: Any) -> Any:
    defaults = _config_defaults()
    if key not in defaults:
        raise ValueError(f"Unknown BallTrackConfig field: {key}")

    target = defaults[key]
    target_type = type(target)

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
    compute_profile = resolve_compute_profile(getattr(args, "compute_profile", STANDARD))
    detector = RFDETRRoiBallDetector(
        model_name=args.model_name,
        pretrain_weights=str(args.weights),
        gpu_inference=compute_profile.gpu_inference,
        half_precision=compute_profile.half_precision,
        batch_size=compute_profile.ball_tile_batch,
        engine=compute_profile.ball_engine,
    )
    guard_path = getattr(args, "warm_up_pitch_guard_mask", None)
    pitch_guard = load_field_of_play_mask(guard_path) if guard_path is not None else None
    if pitch_guard is not None and pitch_guard.inside.shape != (
        int(np.ceil(frame_height / pitch_guard.cell_px)),
        int(np.ceil(frame_width / pitch_guard.cell_px)),
    ):
        raise ValueError(f"Pitch guard mask {guard_path} was built for a different frame size")
    manager = BallTrackManagerV2(
        detector=detector,
        frame_width=frame_width,
        frame_height=frame_height,
        config=config,
        field_of_play=field_of_play,
        batch_tiles=compute_profile.batch_ball_tiles,
        warm_up_pitch_guard=pitch_guard,
        warm_up_confirm_frames=getattr(args, "warm_up_confirm_frames", None),
    )
    seed_path = getattr(args, "seed_static_spots", None)
    seeded = None if seed_path is None else manager.seed_static_spots(load_static_spots(seed_path), start_frame)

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
            {
                "x_px": float(s["x"]),
                "y_px": float(s["y"]),
                "first_frame": int(s["first"]),
                "last_frame": int(s["last"]),
                **({"seeded": True} if s.get("seeded") else {}),
                **({"confirmed_frame": int(s["confirmed"])} if "confirmed" in s else {}),
            }
            for s in manager.static_spot_history
        ],
        "config": config.__dict__,
        "compute_profile": compute_profile.to_dict(),
    }
    if seed_path is not None:
        meta["static_spot_seed"] = {"path": str(seed_path), "seeded": seeded}
        if pitch_guard is not None:
            meta["static_spot_seed"]["pitch_guard"] = {
                "mask": str(guard_path),
                "off_pitch_m": pitch_guard.margin_m,
                "not_seeded": int(manager.stats.get("static_spots_seed_pitch_guarded", 0)),
            }
        if manager.warm_up_confirm_frames:
            meta["static_spot_seed"]["confirm_guard"] = {
                "confirm_frames": int(manager.warm_up_confirm_frames),
                "spots": manager.warm_up_spot_checks,
                "still_provisional": len(manager.provisional_spots),
            }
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
