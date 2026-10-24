from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ball_track_manager_v2 import (
    BallTrackConfig,
    BallTrackManagerV2,
    BallTrackObservation,
    RFDETRRoiBallDetector,
    frames_on_static_spots,
)
from .compute_profile import ComputeProfile
from .field_of_play import build_field_of_play_mask
from .io_models import FieldSpec
from .metric_projection import (
    ImagePointTransform,
    clamp_to_field,
    project_point_to_field,
    transform_point,
)
from .video_frames import frame_reader

PROMOTED_BALL_TRACK_CONFIG_NAME = (
    "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
)


def default_product_ball_track_config_path() -> Path:
    """Return the promoted integrated-product tracker configuration."""
    return Path(__file__).resolve().parents[2] / "configs" / PROMOTED_BALL_TRACK_CONFIG_NAME


def load_ball_track_config(config_json: Optional[Path] = None) -> BallTrackConfig:
    if config_json is None:
        config_json = default_product_ball_track_config_path()
    if not config_json.exists():
        return BallTrackConfig()
    with config_json.open("r", encoding="utf-8") as f:
        overrides = json.load(f)
    from dataclasses import fields as dc_fields

    valid = {fld.name for fld in dc_fields(BallTrackConfig)}
    kwargs = {k: v for k, v in overrides.items() if k in valid}
    return BallTrackConfig(**kwargs)


def make_ball_detector(model_name: str, weights_path: Path, compute_profile: ComputeProfile) -> RFDETRRoiBallDetector:
    return RFDETRRoiBallDetector(
        model_name=model_name,
        pretrain_weights=str(weights_path),
        gpu_inference=compute_profile.gpu_inference,
        half_precision=compute_profile.half_precision,
        batch_size=compute_profile.ball_tile_batch,
        engine=compute_profile.ball_engine,
    )


# The warm-up pitch guard's grid: finer than the field-of-play filter's 8 px. QF-1's spare ball lies 0.6-0.8 m
# beyond the far touchline by its centre, about 3 px in the image: there an 8-px cell spans 1.5-1.7 m down.
WARM_UP_PITCH_GUARD_CELL_PX = 2


def load_static_spots(path: Path, camera_id: Optional[str] = None) -> List[Dict[str, float]]:
    """Static spots to hand over to a tracker (``seed_static_spots``) from a JSON file: a list of spots,
    an object holding one under "static_spots" (a ball run's result, or a survey's), or an object with one
    of those per camera id. Spots are in the camera's pixels, ``{"x_px", "y_px", ...}`` as runs write them."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and camera_id is not None and camera_id in payload:
        payload = payload[camera_id]
    if isinstance(payload, dict):
        payload = payload["static_spots"]
    return [{"x": float(spot["x_px"]), "y": float(spot["y_px"])} for spot in payload]


def run_ball_tracking_single_camera(
    video_path: Path,
    camera_id: str,
    weights_path: Path,
    model_name: str,
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    config: Optional[BallTrackConfig] = None,
    image_point_transform: ImagePointTransform | None = None,
    compute_profile: ComputeProfile | None = None,
    detector: RFDETRRoiBallDetector | None = None,
    start_frame: int = 0,
    end_frame: int | None = None,
    log_sweeps: bool = False,
    survey_from: int | None = None,
    seed_static_spots: Sequence[Dict[str, float]] | None = None,
    survey_global_tiles: bool = False,
    warm_up_pitch_guard_m: float | None = None,
    warm_up_confirm_frames: int | None = None,
) -> Dict[str, Any]:
    """Run ball tracker on a single camera and return per-frame ball positions in metric coords.

    ``image_point_transform`` is the same per-camera transform used by the player
    projection path (pinhole for A, fisheye for B). The detected ball pixel is
    moved into the calibration anchor space via this transform before the
    homography is applied — so the ball respects whichever calibration is active.

    ``detector`` is a detector shared with the other camera when both are tracked at the same time
    (it serves one call at a time); by default the camera loads its own.

    ``start_frame``/``end_frame`` limit the run to those frames (a match chunk). Frames keep their
    index in the whole video, so the tracker's frame-count rhythms (surveys, sweeps) stay in step
    with a whole-video run; the tracker starts fresh at ``start_frame``.

    ``log_sweeps`` adds the tracker's search log (``sweep_log``: one record per detector search, see
    ``BallTrackManagerV2``) for cost studies. It is off by default, and the result is then unchanged.

    Two opt-in ways to start knowing the static spots, so that a chunk's tracked warm-up can be short
    (BALL_WARMUP_SPOTS_2026_10.md); both are off by default. ``survey_from`` runs the survey-only warm-up
    over frames ``survey_from`` to ``start_frame`` first: the static-spot survey on every 30th frame
    and nothing else (``BallTrackManagerV2.survey_step``; ``survey_global_tiles`` adds the global sweep's
    tiles). ``seed_static_spots`` hands over spots learned
    elsewhere (``load_static_spots``), known from the first frame read. The result still holds the
    tracked frames only, from ``start_frame``, and says how the warm-up went under ``warm_up``.

    ``warm_up_pitch_guard_m`` (opt-in, off by default) keeps both from hiding a ball resting on the pitch:
    the survey-only warm-up then watches only what lies more than that many metres off the pitch, and
    spots handed over closer than that are not taken (``BallTrackManagerV2.warm_up_pitch_guard``).
    ``warm_up_confirm_frames`` (opt-in, off by default) is the other guard: what the survey learned or was
    handed is only watched over that many tracked frames, released if it wanders and confirmed if not
    (``BallTrackManagerV2.warm_up_confirm_frames``); the result's ``warm_up`` says what became of each spot.
    """
    if config is None:
        config = load_ball_track_config()
    compute_profile = compute_profile or ComputeProfile()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    field_of_play = None
    if config.field_of_play_filter_enabled:
        field_of_play = build_field_of_play_mask(
            width,
            height,
            homography_img_to_field,
            field_spec,
            image_point_transform,
            margin_m=float(config.field_of_play_margin_m),
        )
    pitch_guard = None
    if warm_up_pitch_guard_m is not None:
        pitch_guard = build_field_of_play_mask(
            width,
            height,
            homography_img_to_field,
            field_spec,
            image_point_transform,
            margin_m=float(warm_up_pitch_guard_m),
            cell_px=WARM_UP_PITCH_GUARD_CELL_PX,
        )

    if detector is None:
        detector = make_ball_detector(model_name, weights_path, compute_profile)
    manager = BallTrackManagerV2(
        detector=detector,
        frame_width=width,
        frame_height=height,
        config=config,
        batch_tiles=compute_profile.batch_ball_tiles,
        field_of_play=field_of_play,
        log_sweeps=log_sweeps,
        warm_up_pitch_guard=pitch_guard,
        warm_up_confirm_frames=warm_up_confirm_frames,
    )

    first_frame = int(start_frame) if survey_from is None else int(survey_from)
    if not 0 <= first_frame <= int(start_frame):
        raise ValueError(f"The survey warm-up must start between frame 0 and {start_frame}, not at {survey_from}")
    seeded = None if seed_static_spots is None else manager.seed_static_spots(seed_static_spots, first_frame)
    known_at_start = None

    frames: List[Dict[str, Any]] = []
    frame_index = first_frame
    read = frame_reader(cap, video_path, first_frame, end_frame)

    while True:
        ok, frame_bgr = read()
        if not ok:
            break
        if frame_index < int(start_frame):
            manager.survey_step(frame_bgr, frame_index, global_tiles=survey_global_tiles)
            frame_index += 1
            continue
        if known_at_start is None:
            known_at_start = len(manager.static_spots)
            provisional_at_start = len(manager.provisional_spots)

        observation, _debug = manager.step(frame_bgr, frame_index)
        entry = _observation_to_frame_entry(
            observation=observation,
            frame_index=frame_index,
            camera_id=camera_id,
            homography=homography_img_to_field,
            field_spec=field_spec,
            image_point_transform=image_point_transform,
        )
        frames.append(entry)
        frame_index += 1

    cap.release()
    if known_at_start is None:
        known_at_start = len(manager.static_spots)
        provisional_at_start = len(manager.provisional_spots)

    stats = manager.stats
    if config.static_spot_memory_enabled and config.static_spot_retroactive_drop:
        centres = {int(e["frame_index"]): tuple(e["center_px"]) for e in frames if e.get("ball_detected")}
        dropped = frames_on_static_spots(centres, manager.static_spot_history, float(config.static_spot_radius_px))
        for index in dropped:
            frames[index - int(start_frame)] = {
                "frame_index": index,
                "camera_id": camera_id,
                "ball_detected": False,
                "dropped_on_static_spot_px": frames[index - int(start_frame)]["center_px"],
            }
        stats["static_spot_retro_dropped_frames"] = len(dropped)
    result: Dict[str, Any] = {
        "camera_id": camera_id,
        "fps": fps,
        "total_frames": len(frames),
        "frames": frames,
        "stats": stats,
        "field_of_play": (
            {"margin_m": field_of_play.margin_m, "frame_coverage": round(field_of_play.coverage, 4)}
            if field_of_play is not None
            else None
        ),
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
    }
    if survey_from is not None or seed_static_spots is not None:
        result["warm_up"] = {
            "survey_from": None if survey_from is None else int(survey_from),
            "tracked_from": int(start_frame),
            "surveys": int(stats.get("warmup_surveys", 0)),
            **({"global_surveys": int(stats.get("warmup_global_surveys", 0))} if survey_global_tiles else {}),
            "static_spots_seeded": seeded,
            "static_spots_known_at_tracked_from": known_at_start,
        }
        if pitch_guard is not None:
            result["warm_up"]["pitch_guard"] = {
                "off_pitch_m": float(warm_up_pitch_guard_m),
                "survey_candidates_ignored": int(stats.get("warmup_pitch_guard_ignored", 0)),
                "static_spots_not_seeded": int(stats.get("static_spots_seed_pitch_guarded", 0)),
            }
        if manager.warm_up_confirm_frames:
            result["warm_up"]["confirm_guard"] = {
                "confirm_frames": int(manager.warm_up_confirm_frames),
                "provisional_at_tracked_from": provisional_at_start,
                "spots": manager.warm_up_spot_checks,
                "still_provisional": [
                    {"x": round(float(s["x"]), 1), "y": round(float(s["y"]), 1), "first": int(s["first"])}
                    for s in manager.provisional_spots
                ],
            }
    if manager.sweep_log is not None:
        result["sweep_log"] = [{"camera": camera_id, **record} for record in manager.sweep_log]
    return result


def _observation_to_frame_entry(
    observation: Optional[BallTrackObservation],
    frame_index: int,
    camera_id: str,
    homography: np.ndarray,
    field_spec: FieldSpec,
    image_point_transform: ImagePointTransform | None = None,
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
    field_xy_unclamped = project_point_to_field((px, py), homography)
    field_xy = clamp_to_field(field_xy_unclamped, field_spec)
    clamp_distance_m = float(
        np.linalg.norm(np.asarray(field_xy_unclamped, dtype=np.float64) - np.asarray(field_xy, dtype=np.float64))
    )
    bbox = getattr(observation, "bbox_xyxy", None)
    size_wh = getattr(observation, "size_wh", None)

    return {
        "frame_index": frame_index,
        "camera_id": camera_id,
        "ball_detected": True,
        "ball_xy_m": [field_xy[0], field_xy[1]],
        "ball_xy_m_unclamped": [field_xy_unclamped[0], field_xy_unclamped[1]],
        "projection_clamp_distance_m": clamp_distance_m,
        "projection_clamped": bool(clamp_distance_m > 1e-6),
        "score": float(observation.score),
        "source": str(observation.source),
        "mode": str(observation.mode.value),
        "center_px": [raw_px, raw_py],
        "raw_center_px": [raw_px, raw_py],
        "projection_input_px": [float(px), float(py)],
        "projection_undistort_mode": (str(image_point_transform.mode) if image_point_transform is not None else "none"),
        "track_id": int(getattr(observation, "track_id", -1)),
        "bbox_xyxy": (
            [float(v) for v in np.asarray(bbox, dtype=np.float64).reshape(-1)[:4]] if bbox is not None else None
        ),
        "size_wh": (
            [float(v) for v in np.asarray(size_wh, dtype=np.float64).reshape(-1)[:2]] if size_wh is not None else None
        ),
    }


def annotate_ball_projection_metadata(
    ball_tracks: Dict[str, Any],
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
) -> Dict[str, Any]:
    """Backfill unclamped field projection metadata on saved ball tracks.

    Older product bundles retained the transformed image point but discarded the
    unclamped field coordinate. Reuse runs therefore could not distinguish an
    in-field measurement from an out-of-field projection pinned to the boundary.
    This helper reconstructs that evidence without rerunning the detector.
    """
    out = {**ball_tracks}
    out_frames: List[Dict[str, Any]] = []
    for frame in ball_tracks.get("frames", []):
        row = dict(frame)
        projection_px = row.get("projection_input_px")
        if row.get("ball_detected") and projection_px is not None:
            field_xy_unclamped = project_point_to_field(
                (float(projection_px[0]), float(projection_px[1])),
                homography_img_to_field,
            )
            field_xy = clamp_to_field(field_xy_unclamped, field_spec)
            clamp_distance_m = float(
                np.linalg.norm(
                    np.asarray(field_xy_unclamped, dtype=np.float64) - np.asarray(field_xy, dtype=np.float64)
                )
            )
            row["ball_xy_m"] = [float(field_xy[0]), float(field_xy[1])]
            row["ball_xy_m_unclamped"] = [
                float(field_xy_unclamped[0]),
                float(field_xy_unclamped[1]),
            ]
            row["projection_clamp_distance_m"] = clamp_distance_m
            row["projection_clamped"] = bool(clamp_distance_m > 1e-6)
        out_frames.append(row)
    out["frames"] = out_frames
    return out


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
    higher = left_frame if float(left_frame.get("score", 0.0)) >= float(right_frame.get("score", 0.0)) else right_frame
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


def _ball_measurement_distance_m(
    left_frame: Dict[str, Any],
    right_frame: Dict[str, Any],
) -> float | None:
    """Return camera disagreement, preferring unclamped coordinates when present."""
    left_xy = left_frame.get("ball_xy_m_unclamped") or left_frame.get("ball_xy_m")
    right_xy = right_frame.get("ball_xy_m_unclamped") or right_frame.get("ball_xy_m")
    if left_xy is None or right_xy is None:
        return None
    return float(np.linalg.norm(np.asarray(left_xy, dtype=np.float64) - np.asarray(right_xy, dtype=np.float64)))


def _fuse_agreeing_ball_frames(
    left_frame: Dict[str, Any],
    right_frame: Dict[str, Any],
    *,
    field_spec: FieldSpec | None,
) -> Dict[str, Any]:
    """Confidence-weight two agreeing camera measurements.

    The higher-score observation remains the metadata donor, while the metric
    position uses both cameras. This reduces source-switch jitter without using
    trajectory history to arbitrate genuine camera disagreement.
    """
    left_score = max(0.0, float(left_frame.get("score", 0.0)))
    right_score = max(0.0, float(right_frame.get("score", 0.0)))
    weight_sum = left_score + right_score
    if weight_sum <= 1e-9:
        left_weight = right_weight = 0.5
    else:
        left_weight = left_score / weight_sum
        right_weight = right_score / weight_sum
    donor = left_frame if left_score >= right_score else right_frame
    out = dict(donor)

    left_xy = np.asarray(left_frame["ball_xy_m"], dtype=np.float64)
    right_xy = np.asarray(right_frame["ball_xy_m"], dtype=np.float64)
    fused_xy = left_weight * left_xy + right_weight * right_xy
    out["ball_xy_m"] = [float(fused_xy[0]), float(fused_xy[1])]

    left_unclamped = left_frame.get("ball_xy_m_unclamped")
    right_unclamped = right_frame.get("ball_xy_m_unclamped")
    if left_unclamped is not None and right_unclamped is not None:
        fused_unclamped = left_weight * np.asarray(left_unclamped, dtype=np.float64) + right_weight * np.asarray(
            right_unclamped, dtype=np.float64
        )
        if field_spec is not None:
            fused_clamped = np.asarray(
                clamp_to_field((float(fused_unclamped[0]), float(fused_unclamped[1])), field_spec),
                dtype=np.float64,
            )
            out["ball_xy_m"] = [float(fused_clamped[0]), float(fused_clamped[1])]
            clamp_distance_m = float(np.linalg.norm(fused_unclamped - fused_clamped))
            out["projection_clamp_distance_m"] = clamp_distance_m
            out["projection_clamped"] = bool(clamp_distance_m > 1e-6)
        out["ball_xy_m_unclamped"] = [
            float(fused_unclamped[0]),
            float(fused_unclamped[1]),
        ]

    out["camera_id"] = "fused"
    out["selected_camera_id"] = str(donor.get("camera_id", "unknown"))
    out["camera_ids"] = ["left", "right"]
    out["camera_scores"] = {"left": left_score, "right": right_score}
    out["camera_xy_m"] = {
        "left": [float(left_xy[0]), float(left_xy[1])],
        "right": [float(right_xy[0]), float(right_xy[1])],
    }
    out["score"] = max(left_score, right_score)
    if left_frame.get("source") == "detection" or right_frame.get("source") == "detection":
        out["source"] = "detection"
    return out


def fuse_ball_timelines(
    left_ball: Dict[str, Any],
    right_ball: Dict[str, Any],
    alignment_left_start: int,
    alignment_right_start: int,
    aligned_frames: int,
    interpolate_max_gap: int = 0,
    cross_camera_consistency: bool = False,
    agree_tol_m: float = 1.5,
    trajectory_tol_m: float = 2.0,
    max_trajectory_gap: int = 8,
    field_spec: FieldSpec | None = None,
    edge_prediction_score_max: float = 0.30,
    edge_prediction_margin_m: float = 0.35,
    fps: float = 30.0,
    max_speed_mps: float = 35.0,
    fuse_agreeing_detections: bool = True,
    max_projection_clamp_distance_m: float | None = 0.75,
) -> List[Dict[str, Any]]:
    """Fuse ball detections with the trust-aware product defaults.

    Pipeline (in order):
      1. Confidence-weight agreeing real detections; otherwise retain the
         auditable higher-score disagreement decision.
      2. sanitise_ball_timeline() — velocity gate + re-entry guard removes physically
         impossible jumps and oscillating false positives.
      3. Optionally interpolate explicitly requested short gaps. Product callers
         leave interpolation disabled, and rejected rows can never be filled.
    """
    left_frames = left_ball.get("frames", [])
    right_frames = right_ball.get("frames", [])

    left_by_idx = {f["frame_index"]: f for f in left_frames}
    right_by_idx = {f["frame_index"]: f for f in right_frames}

    timeline: List[Dict[str, Any]] = []
    last_xy: "np.ndarray | None" = None
    last_accepted_idx: int = -(10**9)

    for aligned_idx in range(aligned_frames):
        left_idx = alignment_left_start + aligned_idx
        right_idx = alignment_right_start + aligned_idx

        left_frame = left_by_idx.get(left_idx)
        right_frame = right_by_idx.get(right_idx)

        left_det = left_frame and left_frame.get("ball_detected", False)
        right_det = right_frame and right_frame.get("ball_detected", False)

        agreement_distance_m: float | None = None
        fusion_decision: str
        if left_det and right_det:
            agreement_distance_m = _ball_measurement_distance_m(left_frame, right_frame)
            if (
                fuse_agreeing_detections
                and left_frame.get("source") == "detection"
                and right_frame.get("source") == "detection"
                and agreement_distance_m is not None
                and agreement_distance_m <= float(agree_tol_m)
            ):
                winner = _fuse_agreeing_ball_frames(
                    left_frame,
                    right_frame,
                    field_spec=field_spec,
                )
                fusion_decision = "fused_agree"
            elif cross_camera_consistency:
                winner = _fuse_pick_consistent(
                    left_frame,
                    right_frame,
                    last_xy,
                    frames_since=aligned_idx - last_accepted_idx,
                    agree_tol_m=agree_tol_m,
                    trajectory_tol_m=trajectory_tol_m,
                    max_trajectory_gap=max_trajectory_gap,
                )
                higher = (
                    left_frame
                    if float(left_frame.get("score", 0.0)) >= float(right_frame.get("score", 0.0))
                    else right_frame
                )
                if agreement_distance_m is not None and agreement_distance_m <= float(agree_tol_m):
                    fusion_decision = "higher_score_agreement"
                elif winner is not higher:
                    fusion_decision = "trajectory_consistent_disagreement"
                else:
                    fusion_decision = "higher_score_disagreement"
            else:
                left_score = float(left_frame.get("score", 0.0))
                right_score = float(right_frame.get("score", 0.0))
                winner = left_frame if left_score >= right_score else right_frame
                fusion_decision = (
                    "higher_score_agreement"
                    if agreement_distance_m is not None and agreement_distance_m <= float(agree_tol_m)
                    else "higher_score_disagreement"
                )
        elif left_det:
            winner = left_frame
            fusion_decision = "left_only"
        elif right_det:
            winner = right_frame
            fusion_decision = "right_only"
        else:
            winner = None
            fusion_decision = "no_detection"

        if winner and winner.get("ball_detected"):
            entry = {
                "aligned_frame_index": aligned_idx,
                "ball_detected": True,
                "ball_xy_m": winner["ball_xy_m"],
                "score": float(winner.get("score", 0.0)),
                "source": winner.get("source", "detection"),
                "camera_id": winner.get("camera_id", "unknown"),
                "camera_frame_index": int(winner.get("frame_index", -1)),
                "fusion_decision": fusion_decision,
                "camera_agreement_distance_m": agreement_distance_m,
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
                "projection_clamp_distance_m",
                "projection_clamped",
                "selected_camera_id",
                "camera_ids",
                "camera_scores",
                "camera_xy_m",
            ):
                if key in winner:
                    entry[key] = winner.get(key)
            timeline.append(entry)
            xy = winner.get("ball_xy_m")
            if xy is not None:
                last_xy = np.asarray(xy, dtype=float)
                last_accepted_idx = aligned_idx
        else:
            timeline.append(
                {
                    "aligned_frame_index": aligned_idx,
                    "ball_detected": False,
                }
            )

    timeline = sanitise_ball_timeline(
        timeline,
        fps=fps,
        max_speed_mps=max_speed_mps,
        field_spec=field_spec,
        edge_prediction_score_max=edge_prediction_score_max,
        edge_prediction_margin_m=edge_prediction_margin_m,
        max_projection_clamp_distance_m=max_projection_clamp_distance_m,
    )

    if interpolate_max_gap > 0:
        timeline = interpolate_ball_timeline(
            timeline,
            max_gap=interpolate_max_gap,
            fps=fps,
            max_speed_mps=max_speed_mps,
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
    max_projection_clamp_distance_m: float | None = None,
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
        original = dict(result[i])
        original["ball_detected"] = False
        original["source_before_rejection"] = original.get("source")
        original["source"] = reason
        result[i] = original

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

    def _is_excessively_clamped(frame: Dict[str, Any]) -> bool:
        if max_projection_clamp_distance_m is None:
            return False
        clamp_distance_m = frame.get("projection_clamp_distance_m")
        if clamp_distance_m is None:
            return False
        return float(clamp_distance_m) > float(max_projection_clamp_distance_m)

    for i, frame in enumerate(result):
        if not frame.get("ball_detected"):
            # Track gap for re-entry guard trigger
            if last_accepted_i is not None and not in_reentry:
                gap = i - last_accepted_i
                if gap > reentry_gap_frames:
                    in_reentry = True
                    pending.clear()
            continue

        if _is_excessively_clamped(frame):
            _reject(i, "rejected_projection_clamp")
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
    max_gap: int = 15,
    fps: float = 30.0,
    max_speed_mps: float = 35.0,
) -> List[Dict[str, Any]]:
    """Linearly interpolate ball positions across short gaps between real detections.

    Only fills gaps where:
      - The gap length ≤ ``max_gap`` frames, AND
      - The straight-line endpoint distance is physically achievable at
        ``max_speed_mps`` within the gap time (plausibility gate).

    Gaps that fail the plausibility gate are left dark — the trail will ghost
    and then reappear at the next real detection rather than drawing an
    impossible straight line across the field.

    Interpolated entries are tagged ``source='interpolated'`` so consumers can
    distinguish them from real detections.
    """
    max_dist_per_frame = max_speed_mps / fps

    det_indices: List[int] = [
        i for i, f in enumerate(timeline) if f.get("ball_detected") and f.get("source") == "detection"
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

        # Never resurrect a measurement that the sanitizer explicitly rejected.
        # Interpolation is optional legacy behavior; a rejection is authoritative.
        if any(str(timeline[i].get("source", "")).startswith("rejected_") for i in range(i_start + 1, i_end)):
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
                "camera_id": "interpolated",
            }

    return result


def _is_ball_on_field_edge(
    xy_m: List[float] | Tuple[float, float],
    field_spec: FieldSpec | None,
    *,
    tolerance_m: float = 1e-5,
) -> bool:
    if field_spec is None:
        return False
    x_m, y_m = float(xy_m[0]), float(xy_m[1])
    return min(
        abs(x_m),
        abs(x_m - float(field_spec.length_m)),
        abs(y_m),
        abs(y_m - float(field_spec.width_m)),
    ) <= float(tolerance_m)


def _smooth_ball_segment(
    points: np.ndarray,
    *,
    smoothing_passes: int,
) -> np.ndarray:
    """Centered robust smoothing that preserves constant-velocity motion."""
    if len(points) < 3:
        return points.copy()

    smoothed = points.copy()
    median = smoothed.copy()
    for i in range(1, len(smoothed) - 1):
        median[i] = np.median(smoothed[i - 1 : i + 2], axis=0)
    smoothed = median

    for _ in range(max(0, int(smoothing_passes))):
        filtered = smoothed.copy()
        filtered[1:-1] = (smoothed[:-2] + 2.0 * smoothed[1:-1] + smoothed[2:]) / 4.0
        smoothed = filtered
    return smoothed


def prepare_ball_timeline_for_display(
    timeline: List[Dict[str, Any]],
    *,
    fps: float = 30.0,
    field_spec: FieldSpec | None = None,
    smoothing_passes: int = 2,
    max_speed_mps: float = 35.0,
    camera_switch_reset_speed_mps: float = 20.0,
    camera_disagreement_max_m: float = 1.5,
    max_projection_clamp_distance_m: float = 0.75,
    edge_score_min: float = 0.50,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build an honest, stable ball timeline for the product minimap only.

    Analytics retain the sanitized measurement timeline. The display timeline:

    * never treats tracker predictions or linear interpolation as measurements;
    * hides projections clamped too far back onto the field;
    * shows edge-pinned or camera-disagreeing measurements as uncertain dots,
      but never connects them into the trusted trail; and
    * applies centered, segment-local smoothing with no causal lag.

    Missing or uncertain frames break a segment, so smoothing cannot bridge a
    rejected measurement or fabricate a path across an occlusion.
    """
    fps = max(float(fps), 1e-6)
    output: List[Dict[str, Any]] = []
    segment_members: Dict[int, List[int]] = {}
    segment_id = -1
    previous_trusted: Tuple[int, np.ndarray, str] | None = None

    stats: Dict[str, Any] = {
        "input_detected_frames": 0,
        "output_detected_frames": 0,
        "trusted_trail_frames": 0,
        "uncertain_edge_frames": 0,
        "uncertain_disagreement_frames": 0,
        "rejected_prediction_frames": 0,
        "rejected_interpolated_frames": 0,
        "rejected_projection_clamp_frames": 0,
        "rejected_low_score_edge_frames": 0,
        "trail_segment_count": 0,
        "trail_reset_gap_frames": 0,
        "trail_reset_speed_frames": 0,
        "trail_reset_camera_switch_frames": 0,
        "smoothed_frames": 0,
        "smoothing_passes": max(0, int(smoothing_passes)),
        "max_speed_mps": float(max_speed_mps),
        "camera_switch_reset_speed_mps": float(camera_switch_reset_speed_mps),
        "camera_disagreement_max_m": float(camera_disagreement_max_m),
        "max_projection_clamp_distance_m": float(max_projection_clamp_distance_m),
        "edge_score_min": float(edge_score_min),
    }

    def _reject_for_display(row: Dict[str, Any], reason: str) -> Dict[str, Any]:
        rejected = dict(row)
        rejected["ball_detected_raw"] = bool(row.get("ball_detected"))
        if row.get("ball_xy_m") is not None:
            rejected["ball_xy_m_raw"] = [float(v) for v in row["ball_xy_m"][:2]]
        rejected["ball_detected"] = False
        rejected["display_rejection_reason"] = reason
        rejected["display_trail_eligible"] = False
        return rejected

    for frame in timeline:
        row = dict(frame)
        if not row.get("ball_detected") or row.get("ball_xy_m") is None:
            row["ball_detected_raw"] = bool(row.get("ball_detected"))
            output.append(row)
            continue

        stats["input_detected_frames"] += 1
        source = str(row.get("source", "detection"))
        if source == "prediction":
            output.append(_reject_for_display(row, "prediction"))
            stats["rejected_prediction_frames"] += 1
            continue
        if source == "interpolated":
            output.append(_reject_for_display(row, "interpolated"))
            stats["rejected_interpolated_frames"] += 1
            continue

        clamp_distance_m = float(row.get("projection_clamp_distance_m", 0.0) or 0.0)
        if clamp_distance_m > float(max_projection_clamp_distance_m):
            output.append(_reject_for_display(row, "projection_clamp"))
            stats["rejected_projection_clamp_frames"] += 1
            continue

        xy = np.asarray(row["ball_xy_m"], dtype=np.float64)
        row["ball_detected_raw"] = True
        row["ball_xy_m_raw"] = [float(xy[0]), float(xy[1])]
        on_edge = bool(row.get("projection_clamped")) or _is_ball_on_field_edge(row["ball_xy_m"], field_spec)
        if on_edge and float(row.get("score", 0.0)) < float(edge_score_min):
            output.append(_reject_for_display(row, "low_score_edge"))
            stats["rejected_low_score_edge_frames"] += 1
            continue

        disagreement_m = row.get("camera_agreement_distance_m")
        camera_disagreement = disagreement_m is not None and float(disagreement_m) > float(camera_disagreement_max_m)
        trail_eligible = not on_edge and not camera_disagreement
        if on_edge:
            row["display_trust"] = "uncertain_edge"
            stats["uncertain_edge_frames"] += 1
        elif camera_disagreement:
            row["display_trust"] = "uncertain_camera_disagreement"
            stats["uncertain_disagreement_frames"] += 1
        else:
            row["display_trust"] = (
                "trusted_fused" if row.get("fusion_decision") == "fused_agree" else "trusted_single_camera"
            )
        row["display_trail_eligible"] = trail_eligible

        if not trail_eligible:
            row["display_trail_reset"] = True
            row["display_segment_id"] = None
            output.append(row)
            stats["output_detected_frames"] += 1
            continue

        idx = int(row.get("aligned_frame_index", len(output)))
        selected_camera = str(row.get("selected_camera_id") or row.get("camera_id", "unknown"))
        reset_reason: str | None = None
        if previous_trusted is None:
            reset_reason = "segment_start"
        else:
            prev_idx, prev_xy, prev_camera = previous_trusted
            gap_frames = idx - prev_idx
            if gap_frames != 1:
                reset_reason = "gap"
                stats["trail_reset_gap_frames"] += 1
            else:
                speed_mps = float(np.linalg.norm(xy - prev_xy)) * fps
                if speed_mps > float(max_speed_mps):
                    reset_reason = "speed"
                    stats["trail_reset_speed_frames"] += 1
                elif selected_camera != prev_camera and speed_mps > float(camera_switch_reset_speed_mps):
                    reset_reason = "camera_switch"
                    stats["trail_reset_camera_switch_frames"] += 1

        if reset_reason is not None:
            segment_id += 1
            row["display_trail_reset"] = True
            row["display_trail_reset_reason"] = reset_reason
            stats["trail_segment_count"] += 1
        else:
            row["display_trail_reset"] = False
        row["display_segment_id"] = segment_id
        output_index = len(output)
        output.append(row)
        segment_members.setdefault(segment_id, []).append(output_index)
        stats["output_detected_frames"] += 1
        stats["trusted_trail_frames"] += 1
        previous_trusted = (idx, xy, selected_camera)

    displacements: List[float] = []
    for members in segment_members.values():
        points = np.asarray(
            [output[i]["ball_xy_m_raw"] for i in members],
            dtype=np.float64,
        )
        smoothed = _smooth_ball_segment(
            points,
            smoothing_passes=int(smoothing_passes),
        )
        for output_index, smooth_xy, raw_xy in zip(members, smoothed, points):
            output[output_index]["ball_xy_m"] = [float(smooth_xy[0]), float(smooth_xy[1])]
            displacement_m = float(np.linalg.norm(smooth_xy - raw_xy))
            output[output_index]["display_smoothing_displacement_m"] = displacement_m
            displacements.append(displacement_m)
            if displacement_m > 1e-9:
                stats["smoothed_frames"] += 1

    stats["display_displacement_mean_m"] = float(np.mean(displacements)) if displacements else 0.0
    stats["display_displacement_p95_m"] = float(np.percentile(displacements, 95)) if displacements else 0.0
    stats["display_displacement_max_m"] = float(np.max(displacements)) if displacements else 0.0
    return output, stats
