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
from .metric_projection import (
    ImagePointTransform,
    clamp_to_field,
    classify_projection_support,
    project_point_to_field,
    transform_point,
)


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
    image_point_transform: ImagePointTransform | None = None,
    support_reference: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run ball tracker on a single camera and return per-frame ball positions in metric coords.

    ``image_point_transform`` is the same per-camera transform used by the player
    projection path (pinhole for A, fisheye for B). The detected ball pixel is
    moved into the calibration anchor space via this transform before the
    homography is applied — so the ball respects whichever calibration is active.
    """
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
            image_point_transform=image_point_transform,
            support_reference=support_reference,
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
    image_point_transform: ImagePointTransform | None = None,
    support_reference: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if observation is None or not observation.confirmed:
        return {
            "frame_index": frame_index,
            "camera_id": camera_id,
            "ball_detected": False,
        }

    center = observation.center_xy
    raw_px, raw_py = float(center[0]), float(center[1])
    px, py = raw_px, raw_py
    if image_point_transform is not None and image_point_transform.mode != "none":
        px, py = transform_point((px, py), image_point_transform)
    projection_metadata = _ball_projection_metadata(
        point_xy=(px, py),
        homography=homography,
        field_spec=field_spec,
        support_reference=support_reference,
    )
    bbox = getattr(observation, "bbox_xyxy", None)
    size_wh = getattr(observation, "size_wh", None)

    return {
        "frame_index": frame_index,
        "camera_id": camera_id,
        "ball_detected": True,
        **projection_metadata,
        "score": float(observation.score),
        "source": str(observation.source),
        "mode": str(observation.mode.value),
        "center_px": [raw_px, raw_py],
        "raw_center_px": [raw_px, raw_py],
        "projection_input_px": [float(px), float(py)],
        "projection_undistort_mode": (
            str(image_point_transform.mode)
            if image_point_transform is not None
            else "none"
        ),
        "track_id": int(getattr(observation, "track_id", -1)),
        "bbox_xyxy": (
            [float(v) for v in np.asarray(bbox, dtype=np.float64).reshape(-1)[:4]]
            if bbox is not None
            else None
        ),
        "size_wh": (
            [float(v) for v in np.asarray(size_wh, dtype=np.float64).reshape(-1)[:2]]
            if size_wh is not None
            else None
        ),
    }


def _ball_projection_metadata(
    point_xy: Tuple[float, float],
    homography: np.ndarray,
    field_spec: FieldSpec,
    support_reference: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return auditable raw/clamped field projection and calibration support."""
    raw_xy = project_point_to_field(point_xy, homography)
    clamped_xy = clamp_to_field(raw_xy, field_spec)
    clamp_distance_m = float(np.linalg.norm(np.asarray(raw_xy) - np.asarray(clamped_xy)))
    support = (
        classify_projection_support(point_xy, support_reference)
        if support_reference is not None
        else {}
    )
    return {
        "ball_xy_m_unclamped": [float(raw_xy[0]), float(raw_xy[1])],
        "ball_xy_m": [float(clamped_xy[0]), float(clamped_xy[1])],
        "projection_clamped": bool(clamp_distance_m > 1e-6),
        "projection_clamp_distance_m": clamp_distance_m,
        **support,
    }


def annotate_ball_projection_metadata(
    ball_tracks: Dict[str, Any],
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    support_reference: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Enrich saved tracks using their calibration-space projection pixels."""
    for frame in ball_tracks.get("frames", []):
        point = frame.get("projection_input_px")
        if not frame.get("ball_detected") or not point:
            continue
        frame.update(
            _ball_projection_metadata(
                point_xy=(float(point[0]), float(point[1])),
                homography=homography_img_to_field,
                field_spec=field_spec,
                support_reference=support_reference,
            )
        )
    return ball_tracks


def classify_ball_ground_projection(
    frame: Dict[str, Any],
    *,
    boundary_tolerance_m: float = 0.5,
) -> str:
    """Classify whether a monocular ground-plane ball position is renderable."""
    if frame.get("projection_quality") == "unsupported":
        return "unsupported"
    clamp_distance_m = float(frame.get("projection_clamp_distance_m", 0.0) or 0.0)
    if clamp_distance_m <= 1e-6:
        return "trusted_ground_candidate"
    if clamp_distance_m <= float(boundary_tolerance_m):
        return "boundary_uncertain"
    return "outside_rejected"


def gate_ball_ground_projections(
    ball_tracks: Dict[str, Any],
    *,
    boundary_tolerance_m: float = 0.5,
) -> Dict[str, Any]:
    """Suppress untrustworthy exact positions while preserving audit metadata."""
    output = {**ball_tracks, "frames": [dict(frame) for frame in ball_tracks.get("frames", [])]}
    for frame in output["frames"]:
        if not frame.get("ball_detected"):
            continue
        state = classify_ball_ground_projection(
            frame,
            boundary_tolerance_m=boundary_tolerance_m,
        )
        frame["ground_projection_state"] = state
        frame["ground_position_trusted"] = state == "trusted_ground_candidate"
        if not frame["ground_position_trusted"]:
            frame["ball_detected"] = False
            frame["source_before_ground_gate"] = frame.get("source")
            frame["source"] = f"rejected_{state}"
    return output


def _fuse_pick_consistent(
    left_frame: Dict[str, Any],
    right_frame: Dict[str, Any],
    last_xy: "np.ndarray | None",
    frames_since: int,
    agree_tol_m: float,
    trajectory_tol_m: float,
    max_trajectory_gap: int,
) -> Dict[str, Any]:
    """Pick which camera to trust when BOTH detect, using cross-camera agreement.

    Higher *score* is only a tie-breaker. When the two cameras disagree on the
    field position (one is a ghost), prefer the read consistent with the recent
    fused trajectory rather than the louder score — this is what stops a confident
    ghost in one camera from overriding the real ball in the other (the minimap
    spike). Falls back to higher score when positions agree or there is no recent
    trajectory to judge against.
    """
    higher = (
        left_frame
        if float(left_frame.get("score", 0.0)) >= float(right_frame.get("score", 0.0))
        else right_frame
    )
    lxy = left_frame.get("ball_xy_m")
    rxy = right_frame.get("ball_xy_m")
    if lxy is None or rxy is None:
        return higher
    lxy = np.asarray(lxy, dtype=float)
    rxy = np.asarray(rxy, dtype=float)
    if float(np.linalg.norm(lxy - rxy)) <= agree_tol_m:
        return higher  # cameras agree on where the ball is -> trust the more confident read
    if last_xy is not None and frames_since <= max_trajectory_gap:
        dl = float(np.linalg.norm(lxy - last_xy))
        dr = float(np.linalg.norm(rxy - last_xy))
        if min(dl, dr) <= trajectory_tol_m and abs(dl - dr) > 1e-9:
            return left_frame if dl < dr else right_frame  # the one continuing the trajectory
    return higher  # no trajectory basis -> fall back to score


def fuse_ball_timelines(
    left_ball: Dict[str, Any],
    right_ball: Dict[str, Any],
    alignment_left_start: int,
    alignment_right_start: int,
    aligned_frames: int,
    interpolate_max_gap: int = 3,
    interpolate_max_speed_mps: float = 25.0,
    interpolate_same_camera_track_only: bool = True,
    interpolate_detection_endpoints_only: bool = True,
    cross_camera_consistency: bool = False,
    agree_tol_m: float = 1.5,
    trajectory_tol_m: float = 2.0,
    max_trajectory_gap: int = 8,
    field_spec: FieldSpec | None = None,
    edge_prediction_score_max: float = 0.30,
    edge_prediction_margin_m: float = 0.35,
) -> List[Dict[str, Any]]:
    """Fuse ball detections from two cameras, picking the higher-confidence detection per frame.

    Pipeline (in order):
      1. Per-frame camera fusion (higher score wins when both cameras detect).
      2. sanitise_ball_timeline() — velocity gate + re-entry guard removes physically
         impossible jumps and oscillating false positives.
      3. interpolate_ball_timeline() — fills short gaps with linear interpolation,
         but only when the straight-line path is physically plausible.
    """
    left_frames = left_ball.get("frames", [])
    right_frames = right_ball.get("frames", [])

    left_by_idx = {f["frame_index"]: f for f in left_frames}
    right_by_idx = {f["frame_index"]: f for f in right_frames}

    timeline: List[Dict[str, Any]] = []
    last_xy: "np.ndarray | None" = None
    last_accepted_idx: int = -(10 ** 9)

    for aligned_idx in range(aligned_frames):
        left_idx = alignment_left_start + aligned_idx
        right_idx = alignment_right_start + aligned_idx

        left_frame = left_by_idx.get(left_idx)
        right_frame = right_by_idx.get(right_idx)

        left_det = left_frame and left_frame.get("ball_detected", False)
        right_det = right_frame and right_frame.get("ball_detected", False)

        if left_det and right_det:
            if cross_camera_consistency:
                winner = _fuse_pick_consistent(
                    left_frame,
                    right_frame,
                    last_xy,
                    frames_since=aligned_idx - last_accepted_idx,
                    agree_tol_m=agree_tol_m,
                    trajectory_tol_m=trajectory_tol_m,
                    max_trajectory_gap=max_trajectory_gap,
                )
            else:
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
            entry = {
                "aligned_frame_index": aligned_idx,
                "ball_detected": True,
                "ball_xy_m": winner["ball_xy_m"],
                "score": float(winner.get("score", 0.0)),
                "source": winner.get("source", "detection"),
                "camera_id": winner.get("camera_id", "unknown"),
                "camera_frame_index": int(winner.get("frame_index", -1)),
            }
            for key in (
                "center_px",
                "raw_center_px",
                "projection_input_px",
                "projection_undistort_mode",
                "bbox_xyxy",
                "size_wh",
                "track_id",
                "mode",
                "ball_xy_m_unclamped",
                "projection_clamped",
                "projection_clamp_distance_m",
                "inside_anchor_hull",
                "distance_to_anchor_hull_px",
                "below_anchor_band_px",
                "projection_quality",
                "projection_support_score",
                "ground_projection_state",
                "ground_position_trusted",
            ):
                if key in winner:
                    entry[key] = winner.get(key)
            timeline.append(entry)
            xy = winner.get("ball_xy_m")
            if xy is not None:
                last_xy = np.asarray(xy, dtype=float)
                last_accepted_idx = aligned_idx
        else:
            timeline.append({
                "aligned_frame_index": aligned_idx,
                "ball_detected": False,
            })

    timeline = sanitise_ball_timeline(
        timeline,
        field_spec=field_spec,
        edge_prediction_score_max=edge_prediction_score_max,
        edge_prediction_margin_m=edge_prediction_margin_m,
    )

    if interpolate_max_gap > 0:
        timeline = interpolate_ball_timeline(
            timeline,
            max_gap=interpolate_max_gap,
            max_speed_mps=interpolate_max_speed_mps,
            same_camera_track_only=interpolate_same_camera_track_only,
            detection_endpoints_only=interpolate_detection_endpoints_only,
        )

    return timeline


def sanitise_ball_timeline(
    timeline: List[Dict[str, Any]],
    fps: float = 30.0,
    max_speed_mps: float = 35.0,
    reentry_gap_frames: int = 15,
    reentry_min_consecutive: int = 2,
    reentry_max_jump_m: float = 2.0,
    field_spec: FieldSpec | None = None,
    edge_prediction_score_max: float = 0.30,
    edge_prediction_margin_m: float = 0.35,
) -> List[Dict[str, Any]]:
    """Remove physically impossible detections from the fused ball timeline.

    Two passes:

    **Velocity gate** (primary filter)
        For each detected frame, compute the distance from the last *accepted*
        detection and the frame gap between them.  If the implied speed exceeds
        ``max_speed_mps`` (35 m/s covers any real football kick), the frame is
        rejected and marked ``ball_detected=False / source='rejected_velocity'``.
        This kills corner-teleport artefacts and oscillating false positives
        regardless of where on the field they occur.

    **Re-entry guard** (secondary filter)
        After a gap longer than ``reentry_gap_frames`` the tracker has lost the
        ball and we cannot trust a single new detection — it may be a false
        positive on a player's boot or a white marking.  We buffer incoming
        detections and only commit them once ``reentry_min_consecutive``
        consecutive frames all pass the velocity check *relative to each other*
        (max step ≤ ``reentry_max_jump_m``).  Buffered frames that never reach
        the threshold are silently dropped.
    """
    result = [dict(f) for f in timeline]
    max_dist_per_frame = max_speed_mps / fps  # m per frame at max speed

    last_accepted_i: int | None = None
    last_accepted_xy: np.ndarray | None = None

    # Re-entry guard state
    in_reentry: bool = False
    pending: List[int] = []  # indices into result that are buffered

    def _reject(i: int, reason: str) -> None:
        result[i] = {
            "aligned_frame_index": result[i]["aligned_frame_index"],
            "ball_detected": False,
            "source": reason,
        }

    def _flush_pending_as_rejected(reason: str) -> None:
        for pi in pending:
            _reject(pi, reason)
        pending.clear()

    def _is_low_score_edge_prediction(frame: Dict[str, Any]) -> bool:
        if field_spec is None:
            return False
        if frame.get("source") != "prediction":
            return False
        if float(frame.get("score", 0.0)) > float(edge_prediction_score_max):
            return False
        xy = frame.get("ball_xy_m")
        if xy is None:
            return False
        x_m, y_m = float(xy[0]), float(xy[1])
        margin = max(0.0, float(edge_prediction_margin_m))
        return (
            x_m <= margin
            or x_m >= float(field_spec.length_m) - margin
            or y_m <= margin
            or y_m >= float(field_spec.width_m) - margin
        )

    for i, frame in enumerate(result):
        if not frame.get("ball_detected"):
            # Track gap for re-entry guard trigger
            if last_accepted_i is not None and not in_reentry:
                gap = i - last_accepted_i
                if gap > reentry_gap_frames:
                    in_reentry = True
                    pending.clear()
            continue

        if _is_low_score_edge_prediction(frame):
            _reject(i, "rejected_edge_prediction")
            if last_accepted_i is not None and not in_reentry:
                gap = i - last_accepted_i
                if gap > reentry_gap_frames:
                    in_reentry = True
                    pending.clear()
            continue

        xy = np.asarray(frame["ball_xy_m"], dtype=np.float64)

        # ── First detection ever: accept unconditionally ──────────────────────
        if last_accepted_xy is None:
            last_accepted_i = i
            last_accepted_xy = xy.copy()
            in_reentry = False
            continue

        gap = i - last_accepted_i  # frames since last accepted detection
        max_allowed_dist = max_dist_per_frame * gap
        dist = float(np.linalg.norm(xy - last_accepted_xy))

        # ── Velocity gate ─────────────────────────────────────────────────────
        if dist > max_allowed_dist:
            _reject(i, "rejected_velocity")
            # A velocity-gate rejection counts as a gap frame — check if it
            # pushes us into re-entry territory.
            if gap > reentry_gap_frames and not in_reentry:
                in_reentry = True
                pending.clear()
            continue

        # ── Re-entry guard ────────────────────────────────────────────────────
        if in_reentry:
            if not pending:
                # First candidate after the long gap — buffer it
                pending.append(i)
            else:
                last_pending_xy = np.asarray(result[pending[-1]]["ball_xy_m"], dtype=np.float64)
                step_dist = float(np.linalg.norm(xy - last_pending_xy))
                if step_dist <= reentry_max_jump_m:
                    pending.append(i)
                else:
                    # New candidate is inconsistent with the buffer — discard
                    # the buffer and start fresh with the current frame.
                    _flush_pending_as_rejected("rejected_reentry")
                    pending.append(i)

            if len(pending) >= reentry_min_consecutive:
                # Confirmed re-entry: commit all buffered frames
                in_reentry = False
                for pi in pending:
                    last_accepted_i = pi
                    last_accepted_xy = np.asarray(result[pi]["ball_xy_m"], dtype=np.float64)
                pending.clear()
            continue

        # ── Normal accepted detection ─────────────────────────────────────────
        last_accepted_i = i
        last_accepted_xy = xy.copy()

    # Any frames still buffered at end-of-clip didn't reach the threshold → reject
    _flush_pending_as_rejected("rejected_reentry")

    return result


def interpolate_ball_timeline(
    timeline: List[Dict[str, Any]],
    max_gap: int = 3,
    fps: float = 30.0,
    max_speed_mps: float = 25.0,
    same_camera_track_only: bool = True,
    detection_endpoints_only: bool = True,
) -> List[Dict[str, Any]]:
    """Linearly interpolate ball positions across short gaps between real detections.

    Only fills gaps where:
      - The gap length ≤ ``max_gap`` frames, AND
      - The straight-line endpoint distance is physically achievable at
        ``max_speed_mps`` within the gap time (plausibility gate), AND
      - By default, both endpoints are real detections from the same camera
        and tracker id. Cross-camera, reacquire/prediction, and track-switch
        gaps are left blank because they are not constrained trajectories.

    Gaps that fail the plausibility gate are left dark — the trail will ghost
    and then reappear at the next real detection rather than drawing an
    impossible straight line across the field.

    Interpolated entries are tagged ``source='interpolated'`` so consumers can
    distinguish them from real detections.
    """
    max_dist_per_frame = max_speed_mps / fps

    det_indices: List[int] = [
        i for i, f in enumerate(timeline)
        if f.get("ball_detected") and f.get("source", "") not in (
            "interpolated",
            "rejected_velocity",
            "rejected_reentry",
            "rejected_edge_prediction",
        )
    ]

    if len(det_indices) < 2:
        return timeline

    result = [dict(f) for f in timeline]

    for k in range(len(det_indices) - 1):
        i_start = det_indices[k]
        i_end = det_indices[k + 1]
        gap = i_end - i_start - 1

        if gap <= 0 or gap > max_gap:
            continue

        start = timeline[i_start]
        end = timeline[i_end]
        if detection_endpoints_only and (
            str(start.get("source")) != "detection" or str(end.get("source")) != "detection"
        ):
            continue
        if same_camera_track_only:
            start_camera = start.get("camera_id")
            end_camera = end.get("camera_id")
            start_track = start.get("track_id")
            end_track = end.get("track_id")
            if (
                start_camera is None
                or end_camera is None
                or start_camera != end_camera
                or start_track is None
                or end_track is None
                or start_track != end_track
            ):
                continue

        xy_start = np.asarray(timeline[i_start]["ball_xy_m"], dtype=np.float64)
        xy_end = np.asarray(timeline[i_end]["ball_xy_m"], dtype=np.float64)
        dist = float(np.linalg.norm(xy_end - xy_start))
        max_allowed = max_dist_per_frame * (gap + 1)  # total frames including endpoints

        # Plausibility gate — don't interpolate across physically impossible jumps
        if dist > max_allowed:
            continue

        score_start = float(timeline[i_start].get("score", 0.5))
        score_end = float(timeline[i_end].get("score", 0.5))

        for step in range(1, gap + 1):
            t = step / float(gap + 1)
            interp_xy = xy_start + t * (xy_end - xy_start)
            fill_idx = i_start + step
            result[fill_idx] = {
                "aligned_frame_index": result[fill_idx]["aligned_frame_index"],
                "ball_detected": True,
                "ball_xy_m": [float(interp_xy[0]), float(interp_xy[1])],
                "score": float(score_start + t * (score_end - score_start)),
                "source": "interpolated",
                "camera_id": start.get("camera_id", "interpolated"),
                "track_id": start.get("track_id"),
                "interpolation_span_frames": int(gap),
            }

    return result
