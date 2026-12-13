"""Ball tracker V3 for one camera, with V2's call signature and V2's output (ball_tracking.py).

`run_ball_tracking_v3_single_camera` lists every frame's candidates (Stage 1), then chooses the ball path
over the whole stretch (Stages 2-3) and writes one row per frame exactly as V2 does (the same
`_observation_to_frame_entry`: the same projection, clamping and fields), so the post-filter, fusion,
touches, the report and the app read it unchanged. Rows the solver interpolated are V2's
"short_occlusion" mode with source "prediction".
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..ball_track_manager_v2 import BallTrackConfig, RFDETRRoiBallDetector
from ..compute_profile import ComputeProfile
from ..field_of_play import build_field_of_play_mask
from .candidates import CANDIDATES_VERSION, CandidateGenerator, CandidateSettings, settings_json
from .solver import SolverSettings, solve

TRACK_ID_OFFSET = 100000  # as V2: a chain of the path is a track


def _observation(row: Dict[str, Any]) -> SimpleNamespace:
    x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
    detected = row["source"] == "detection"
    return SimpleNamespace(
        confirmed=True,
        center_xy=np.array([x, y], dtype=np.float32),
        score=float(row["score"]),
        source="detection" if detected else "prediction",
        mode=SimpleNamespace(value="visible" if detected else "short_occlusion"),
        track_id=TRACK_ID_OFFSET + int(row["chain"]),
        bbox_xyxy=np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float32),
        size_wh=np.array([w, h], dtype=np.float32),
    )


def run_ball_tracking_v3_single_camera(
    video_path: Path,
    camera_id: str,
    weights_path: Path,
    model_name: str,
    homography_img_to_field: np.ndarray,
    field_spec: Any,
    config: Optional[BallTrackConfig] = None,
    image_point_transform: Any = None,
    compute_profile: Optional[ComputeProfile] = None,
    detector: Optional[RFDETRRoiBallDetector] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    log_sweeps: bool = False,
    proposer_weights: Optional[Path] = None,
    candidate_settings: CandidateSettings = CandidateSettings(),
    solver_settings: SolverSettings = SolverSettings(),
    candidates_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """V2's `run_ball_tracking_single_camera`, tracked by V3. `config` gives the detector's crop geometry,
    size gates and the field-of-play margin; V2's tracking settings are not used. The proposer is
    required: without it every frame would be a full sweep."""
    from ..ball_tracking import frame_reader, load_ball_track_config, make_ball_detector

    if proposer_weights is None:
        raise ValueError("ball tracker v3 needs the motion proposer: pass --ball-proposer weights")
    config = config or load_ball_track_config()
    compute_profile = compute_profile or ComputeProfile()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
    if detector is None:
        detector = make_ball_detector(model_name, weights_path, compute_profile, proposer_enabled=True)
    import torch

    from ..ball_proposer import BallProposer

    device = "cuda" if compute_profile.gpu_inference else ("mps" if torch.backends.mps.is_available() else "cpu")
    proposer = BallProposer(
        proposer_weights,
        width,
        height,
        device=device,
        half_precision=compute_profile.half_precision,
        frame_step=max(1, int(round(fps / 30.0))),
    )
    generator = CandidateGenerator(
        detector, config, width, height, proposer=proposer, field_of_play=field_of_play, settings=candidate_settings
    )
    started = time.time()
    candidate_frames: List[Dict[str, Any]] = []
    read = frame_reader(cap, video_path, start_frame, end_frame)
    frame_index = int(start_frame)
    while True:
        ok, frame_bgr = read()
        if not ok:
            break
        fc = generator.step(frame_bgr, frame_index)
        candidate_frames.append(fc.to_json())
        frame_index += 1
    cap.release()
    candidates_s = time.time() - started
    record = {
        "version": CANDIDATES_VERSION,
        "clip_id": f"{Path(video_path).stem}:{camera_id}",
        "fps": fps,
        "width": width,
        "height": height,
        "settings": settings_json(candidate_settings),
        "frames": candidate_frames,
    }
    if candidates_out is not None:
        candidates_out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(candidates_out, "wt", encoding="utf-8") as f:
            json.dump(record, f)
    return track_from_candidates(
        record,
        camera_id=camera_id,
        homography_img_to_field=homography_img_to_field,
        field_spec=field_spec,
        image_point_transform=image_point_transform,
        solver_settings=solver_settings,
        field_of_play=field_of_play,
        candidates_s=candidates_s,
    )


def track_from_candidates(
    record: Dict[str, Any],
    camera_id: str,
    homography_img_to_field: np.ndarray,
    field_spec: Any,
    image_point_transform: Any = None,
    solver_settings: SolverSettings = SolverSettings(),
    field_of_play: Any = None,
    candidates_s: float = 0.0,
) -> Dict[str, Any]:
    """Stages 2-3 on one camera's saved Stage 1 candidates, written as V2 writes a track. The tracker calls
    this after Stage 1; a saved candidates file re-solved with a later solver gives what that solver would
    have tracked, without the detector."""
    from ..ball_tracking import _observation_to_frame_entry

    candidate_frames = record["frames"]
    fps = float(record.get("fps") or 30.0)
    crops = sum(len(fr.get("crops") or []) for fr in candidate_frames)
    t0 = time.time()
    solved = solve(record, solver_settings) if candidate_frames else {"frames": [], "static_clusters": [], "chains": 0}
    chosen = {int(row["frame_index"]): row for row in solved["frames"] if "x" in row}
    frames = []
    for fr in candidate_frames:
        f = int(fr["f"])
        frames.append(
            _observation_to_frame_entry(
                observation=_observation(chosen[f]) if f in chosen else None,
                frame_index=f,
                camera_id=camera_id,
                homography=homography_img_to_field,
                field_spec=field_spec,
                image_point_transform=image_point_transform,
            )
        )
    n = max(1, len(frames))
    stats = {
        "tracker": "v3",
        "frames": len(frames),
        "frames_with_ball": len(chosen),
        "detections": sum(1 for row in chosen.values() if row["source"] == "detection"),
        "predictions": sum(1 for row in chosen.values() if row["source"] == "prediction"),
        "chains": int(solved.get("chains", 0)),
        "tracklets": int(solved.get("tracklets", 0)),
        "crops_per_frame": round(crops / n, 2),
        "candidates_per_frame": round(sum(len(fr["c"]) for fr in candidate_frames) / n, 2),
        "candidates_s": round(candidates_s, 1),
        "solver_s": round(time.time() - t0, 2),
    }
    return {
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
            {"x_px": c["x"], "y_px": c["y"], "first_frame": c["first"], "last_frame": c["last"]}
            for c in solved.get("static_clusters", [])
            if not c["match_ball"]
        ],
        "ball_tracker": {"version": "v3", "solver": solved.get("version"), "candidates": CANDIDATES_VERSION},
    }
