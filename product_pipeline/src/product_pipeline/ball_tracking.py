from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .ball_track_manager_v2 import (
    BallTrackConfig,
    BallTrackManagerV2,
    BallTrackObservation,
    RFDETRRoiBallDetector,
)
from .io_models import FieldSpec
from .metric_projection import clamp_to_field, parse_camera_intrinsics, project_point_to_field, undistort_point


def load_ball_track_config(config_json: Optional[Path] = None) -> BallTrackConfig:
    if config_json is None:
        config_json = Path(__file__).resolve().parents[2] / "configs" / "ball_track_v2.hybrid_moderate.json"
    if not config_json.exists():
        return BallTrackConfig()
    with config_json.open("r", encoding="utf-8") as f:
        overrides = json.load(f)
    from dataclasses import fields as dc_fields

    valid = {fld.name for fld in dc_fields(BallTrackConfig)}
    kwargs = {k: v for k, v in overrides.items() if k in valid}
    return BallTrackConfig(**kwargs)


def run_ball_tracking_single_camera(
    video_path: Path,
    camera_id: str,
    weights_path: Path,
    model_name: str,
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    config: Optional[BallTrackConfig] = None,
    camera_intrinsics: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run ball tracker on a single camera and return per-frame ball positions in metric coords."""
    if config is None:
        config = load_ball_track_config()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = RFDETRRoiBallDetector(
        model_name=model_name,
        pretrain_weights=str(weights_path),
    )
    manager = BallTrackManagerV2(
        detector=detector,
        frame_width=width,
        frame_height=height,
        config=config,
    )

    camera_matrix, dist_coeffs = parse_camera_intrinsics(camera_intrinsics)

    frames: List[Dict[str, Any]] = []
    frame_index = 0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        observation, _debug = manager.step(frame_bgr, frame_index)
        entry = _observation_to_frame_entry(
            observation=observation,
            frame_index=frame_index,
            camera_id=camera_id,
            homography=homography_img_to_field,
            field_spec=field_spec,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
        )
        frames.append(entry)
        frame_index += 1

    cap.release()

    stats = manager.stats
    return {
        "camera_id": camera_id,
        "fps": fps,
        "total_frames": frame_index,
        "frames": frames,
        "stats": stats,
    }


def _observation_to_frame_entry(
    observation: Optional[BallTrackObservation],
    frame_index: int,
    camera_id: str,
    homography: np.ndarray,
    field_spec: FieldSpec,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
) -> Dict[str, Any]:
    if observation is None or not observation.confirmed:
        return {
            "frame_index": frame_index,
            "camera_id": camera_id,
            "ball_detected": False,
        }

    center = observation.center_xy
    px, py = float(center[0]), float(center[1])
    if camera_matrix is not None and dist_coeffs is not None:
        px, py = undistort_point((px, py), camera_matrix, dist_coeffs)
    field_xy = project_point_to_field((px, py), homography)
    field_xy = clamp_to_field(field_xy, field_spec)

    return {
        "frame_index": frame_index,
        "camera_id": camera_id,
        "ball_detected": True,
        "ball_xy_m": [field_xy[0], field_xy[1]],
        "score": float(observation.score),
        "source": str(observation.source),
        "mode": str(observation.mode.value),
        "center_px": [float(center[0]), float(center[1])],
    }


def fuse_ball_timelines(
    left_ball: Dict[str, Any],
    right_ball: Dict[str, Any],
    alignment_left_start: int,
    alignment_right_start: int,
    aligned_frames: int,
) -> List[Dict[str, Any]]:
    """Fuse ball detections from two cameras, picking the higher-confidence detection per frame."""
    left_frames = left_ball.get("frames", [])
    right_frames = right_ball.get("frames", [])

    left_by_idx = {f["frame_index"]: f for f in left_frames}
    right_by_idx = {f["frame_index"]: f for f in right_frames}

    timeline: List[Dict[str, Any]] = []

    for aligned_idx in range(aligned_frames):
        left_idx = alignment_left_start + aligned_idx
        right_idx = alignment_right_start + aligned_idx

        left_frame = left_by_idx.get(left_idx)
        right_frame = right_by_idx.get(right_idx)

        left_det = left_frame and left_frame.get("ball_detected", False)
        right_det = right_frame and right_frame.get("ball_detected", False)

        if left_det and right_det:
            left_score = float(left_frame.get("score", 0.0))
            right_score = float(right_frame.get("score", 0.0))
            winner = left_frame if left_score >= right_score else right_frame
        elif left_det:
            winner = left_frame
        elif right_det:
            winner = right_frame
        else:
            winner = None

        if winner and winner.get("ball_detected"):
            timeline.append({
                "aligned_frame_index": aligned_idx,
                "ball_detected": True,
                "ball_xy_m": winner["ball_xy_m"],
                "score": float(winner.get("score", 0.0)),
                "source": winner.get("source", "detection"),
                "camera_id": winner.get("camera_id", "unknown"),
            })
        else:
            timeline.append({
                "aligned_frame_index": aligned_idx,
                "ball_detected": False,
            })

    return timeline
