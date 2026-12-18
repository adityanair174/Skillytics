"""Per-window camera pose: project each frame with the camera pose measured around its own time.

The drift gate (``calibration_drift_gate``) measures a moved camera's pose in every window of the game
(``reference_to_target``: the undistorted-image motion from the ground's reference pose, a pure camera
rotation). One pose per game is the medoid window; the game calibration is the reference re-aimed to it and
solved as usual (``homography_img_to_field``, the base). A pose schedule keeps that solve and adds, per
frame, the small rotation from the base pose to the pose at that frame's time:

    H(t) = H_base . M_base . M(t)^-1

where ``M(t)`` is the measured rotation interpolated (on the rotation group) between the windows either side
of ``t``, held at the first and last window. A frame of the base window is projected as before.

Frame times are ``frame_index / fps`` with the fps the gate read from the same video, so the schedule and the
detections share one clock. The schedule is written into the run's pose-check record
(``calibration_pose_check``), so a rerun can rebuild exactly the homographies the run used.
"""

from __future__ import annotations

import bisect
from typing import Any, Callable, Dict, List, Mapping, Optional

import cv2
import numpy as np

SCHEDULE_VERSION = "pose_schedule/1.0.0"


def _rotation(H: Any, P: np.ndarray) -> np.ndarray:
    from .calibration_drift_gate import homography_rotation

    return homography_rotation(np.asarray(H, dtype=np.float64), P)


def camera_schedule(info: Mapping[str, Any], P: np.ndarray) -> Dict[str, Any]:
    """The schedule block for one corrected camera, from its gate summary (every window verified)."""
    windows = info["windows"]
    if not windows or any("reference_to_target" not in w for w in windows):
        raise ValueError("a pose schedule needs a measured pose in every window")
    base = [w for w in windows if w["window_start_s"] == info["game_pose_window_start_s"]]
    if len(base) != 1:
        raise ValueError("the game pose window is not one of the measured windows")
    return {
        "version": SCHEDULE_VERSION,
        "fps": float(info["fps"]),
        "P": np.asarray(P, dtype=np.float64).tolist(),
        "base_window_start_s": float(info["game_pose_window_start_s"]),
        "base_reference_to_target": [list(map(float, row)) for row in info["game_reference_to_target"]],
        "windows": [
            {
                "window_start_s": float(w["window_start_s"]),
                "pose_time_s": float(w["pose_time_s"]),
                "reference_to_target": [list(map(float, row)) for row in w["reference_to_target"]],
            }
            for w in windows
        ],
        "max_window_step_p90_m": info.get("max_window_step_p90_m"),
    }


class PoseSchedule:
    """Homography image -> field for any frame of one camera, from a schedule block and the base solve."""

    def __init__(self, schedule: Mapping[str, Any], base_homography_img_to_field: Any) -> None:
        self.P = np.asarray(schedule["P"], dtype=np.float64)
        self.P_inv = np.linalg.inv(self.P)
        self.fps = float(schedule["fps"])
        windows = sorted(schedule["windows"], key=lambda w: float(w["pose_time_s"]))
        self.times: List[float] = [float(w["pose_time_s"]) for w in windows]
        if len(set(self.times)) != len(self.times):
            raise ValueError("two windows share one pose time")
        self.rotations = [_rotation(w["reference_to_target"], self.P) for w in windows]
        # The base solve already holds the base pose; each frame's homography removes it and applies its own.
        H_base = np.asarray(base_homography_img_to_field, dtype=np.float64)
        M_base = self._homography(_rotation(schedule["base_reference_to_target"], self.P))
        self._field_from_reference = H_base @ M_base
        self._cache: Dict[int, np.ndarray] = {}

    def _homography(self, R: np.ndarray) -> np.ndarray:
        return self.P @ R @ self.P_inv

    def rotation_at(self, time_s: float) -> np.ndarray:
        """The camera rotation (from the reference pose) at ``time_s``."""
        if time_s <= self.times[0]:
            return self.rotations[0]
        if time_s >= self.times[-1]:
            return self.rotations[-1]
        i = bisect.bisect_right(self.times, time_s) - 1
        a, b = self.rotations[i], self.rotations[i + 1]
        alpha = (time_s - self.times[i]) / (self.times[i + 1] - self.times[i])
        step, _ = cv2.Rodrigues(a.T @ b)
        partial, _ = cv2.Rodrigues(step * alpha)
        return a @ partial

    def homography_at_time(self, time_s: float) -> np.ndarray:
        H = self._field_from_reference @ np.linalg.inv(self._homography(self.rotation_at(time_s)))
        return H / H[2, 2]

    def homography_at(self, frame_index: int) -> np.ndarray:
        """Image -> field homography for one frame of this camera's video."""
        frame_index = int(frame_index)
        if frame_index not in self._cache:
            self._cache[frame_index] = self.homography_at_time(frame_index / self.fps)
        return self._cache[frame_index]


def run_pose_schedules(
    pose_check_record: Optional[Mapping[str, Any]], calibration: Mapping[str, Any]
) -> Dict[str, Callable[[int], np.ndarray]]:
    """Per calibration block (``left_camera``/``right_camera``), the frame -> homography function a run applies.

    Empty unless the run's pose check passed and projected with a schedule; ``calibration`` is the solve of
    the calibration the run projects with (the gate's game calibration).
    """
    from .calibration_drift_gate import CAMERAS
    from .calibration_pose_check import PASSED, PROJECTION_CORRECTED

    record = pose_check_record or {}
    if record.get("status") != PASSED or record.get("projection") != PROJECTION_CORRECTED:
        return {}
    out: Dict[str, Callable[[int], np.ndarray]] = {}
    for cam, schedule in (record.get("pose_schedule") or {}).items():
        block = CAMERAS[cam]
        out[block] = PoseSchedule(schedule, calibration[block]["homography_img_to_field"]).homography_at
    return out
