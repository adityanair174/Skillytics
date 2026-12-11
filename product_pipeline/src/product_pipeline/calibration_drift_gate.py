"""Per-game camera pose check against a ground's validated reference (the "drift gate").

Cameras are fixed per ground, but the mount creeps and gets knocked. A ground's
validated calibration belongs to one camera pose, captured with an empty-pitch
reference frame. Before a game is trusted, each camera's view is matched against
that reference in windows across the whole game, and every window is classified:

* ``unchanged``    - the covered-area shift stays within ``reuse_p90_m``: the
                     reference calibration applies as-is, so its held-out
                     validation still describes this game.
* ``corrected``    - the registration is strong but the camera moved: the
                     calibration is re-derived by composing the measured image
                     motion with the reference homography.
* ``not_verified`` - the registration is too weak to say (new mount position,
                     lens change, a very different scene): re-mark or re-click.

"Covered-area shift" is measured in metres where it matters: the reference
cones (``support_image_points``) are carried into the game image by the measured
motion and projected with the unchanged reference calibration; the distance to
where they really are is how wrong a stale calibration would be there. The far
touchline dominates, because a one-pixel tilt there moves positions ~0.1 m.

The motion model is a pure camera rotation (3 parameters), fitted to SIFT
matches from ``product_pipeline.research.calibration_pose_recovery``. A camera on a
pole turns; a free 8-parameter warp needs matches spread over the whole image and
extrapolates badly when they cluster on the fence and buildings, as they do here.

On 2026-10-10 the gate was checked against cones left on the Pro Kick pitch
during a 33-minute practice: the camera crept 1-2.3 px, and the rotation model
predicted every cone's shift to 0.32 px (cam0) / 0.35 px (cam1) mean error. That
is the evidence that the gate measures the camera, not moving shadows.

A corrected pose keeps the reference's held-out validation only under the
approved inheritance policy (PRODUCT_DECISIONS.md, 2026-10-10): every window
passes the rotation fit, the pose is steady within the game (spread p90 <= 0.25 m)
and the correction is under 2 m (p90). Anything else is written with
``held_out_validation`` unavailable, so metres-based metrics stay withheld.

Lighting. SIFT cannot match a floodlit game to a daylight reference: on a Pro Kick
day/night pair from 2 Jan 2026 none of 50 night windows matched, with or without
contrast equalisation. A ground entry may therefore hold ``extra_references`` (a
floodlit empty-pitch frame, say), each with the camera rotation from the primary
reference measured once through a dusk bridge (``calibration_night_reference``).
Every window is tried against the primary reference first, so daylight games are
decided exactly as before; only a window the primary cannot verify is tried against
the extra references, and a match there is carried back to the primary pose by the
stored rotation. A reference may ask for CLAHE before matching (``preprocess:
clahe``): on that night game it lifted the weaker camera from 150-190 inliers (5 of
25 windows failing) to 470-1130 (none failing).

Per-window pose (``per_window_pose_inheritance/1.0.0``, proposed 2026-12-12, off unless
a ground entry or a run switches it on). One pose per game cannot follow a mount that
creeps: on the 10 Oct practice cam0 crept 0.03 -> 0.44 m in 33 minutes, a spread of
0.24 m against the 0.25 m steady limit, so a 60-minute game would lose its evidence.
Every window already measures its own pose, placed at the middle of the frames it was
sampled from (``pose_time_s``); ``pose_schedule`` projects each frame with the pose
interpolated between the windows either side of it. What then has to stay small is
not the spread over the game but the step between consecutive windows
(``max_window_step_p90_m``, the same p90 metres at the reference support points): a
frame between two windows is projected with a pose between theirs. The policy keeps
the steady limit for that step and the 2 m limit for the correction.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import cv2
import numpy as np
import yaml

from product_pipeline.calibration_evidence import resolve_repo_path
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.research.calibration_pose_recovery import (
    RegistrationThresholds,
    _detect_features,
    _make_detector,
    load_camera_intrinsics,
    register_undistorted_images,
    undistort_image,
)

CAMERAS = {"cam0": "left_camera", "cam1": "right_camera"}
UNCHANGED = "unchanged"
CORRECTED = "corrected"
NOT_VERIFIED = "not_verified"
GATE_VERSION = "calibration_drift_gate/1.1.0"
PRIMARY_REFERENCE = "primary"
PREPROCESSING = ("none", "clahe")


@dataclass(frozen=True)
class DriftGateThresholds:
    # Registration strength (camera-rotation model). Same-session matches on Pro Kick: 580-2300 inliers.
    min_inliers: int = 150
    min_inlier_ratio: float = 0.5
    max_median_reprojection_px: float = 1.0
    min_inlier_hull_fraction: float = 0.10
    # Covered-area shift (p90, metres) up to which the reference calibration is reused unchanged.
    reuse_p90_m: float = 0.25
    # Corrected-pose inheritance (PRODUCT_DECISIONS.md, approved 2026-10-10): steady within the game,
    # and a correction small enough to stay inside the regime the rotation fit was validated in.
    steady_p90_m: float = 0.25
    max_inherited_shift_p90_m: float = 2.0


INHERITANCE_POLICY = "corrected_pose_inheritance/1.0.0"
# Proposed 2026-12-12, not yet approved: each frame projected with the pose measured around its own time.
SCHEDULE_POLICY = "per_window_pose_inheritance/1.0.0"
POLICIES = (INHERITANCE_POLICY, SCHEDULE_POLICY)
# A window's background is the median of frames spread over its first SAMPLE_SPAN_S seconds.
SAMPLE_SPAN_S = 24.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def rotation_homography(R: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Undistorted-image motion of a camera turning by R (pure-rotation model)."""
    H = P @ np.asarray(R, dtype=np.float64) @ np.linalg.inv(P)
    return H / H[2, 2]


def homography_rotation(H: np.ndarray, P: np.ndarray) -> np.ndarray:
    """The rotation behind a pure-rotation image homography, projected onto a proper rotation."""
    R = np.linalg.inv(P) @ np.asarray(H, dtype=np.float64) @ P
    R = R / np.cbrt(np.linalg.det(R))
    U, _, Vt = np.linalg.svd(R)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def _rotation_matrix(value: Any, where: str) -> np.ndarray:
    R = np.asarray(value, dtype=np.float64)
    if (
        R.shape != (3, 3)
        or not np.isfinite(R).all()
        or not np.allclose(R @ R.T, np.eye(3), atol=1e-6)
        or abs(np.linalg.det(R) - 1.0) > 1e-6
    ):
        raise ValueError(f"{where} must be a 3x3 rotation matrix")
    return R


def preprocess_image(image: np.ndarray, method: str) -> np.ndarray:
    """Optional contrast equalisation before feature matching (CLAHE on the LAB lightness)."""
    if method == "none":
        return image
    if method == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    raise ValueError(f"unknown preprocess {method!r} (one of {', '.join(PREPROCESSING)})")


def _references(ground: Mapping[str, Any], cam: str, P: np.ndarray, root: Path | None) -> List[Dict[str, Any]]:
    """The primary reference, then any extra ones (other lighting), each with its motion from the primary."""
    references = [
        {
            "name": PRIMARY_REFERENCE,
            "lighting": ground.get("reference_lighting", "daylight"),
            "frame": resolve_repo_path(ground["reference_frames"][cam], root),
            "preprocess": "none",
            "primary_to_reference": None,
        }
    ]
    for index, extra in enumerate(ground.get("extra_references") or []):
        name = str(extra.get("name") or "")
        where = f"extra_references[{index}] ({name or 'unnamed'})"
        if not name or name in {r["name"] for r in references}:
            raise ValueError(f"{where} needs a unique name other than {PRIMARY_REFERENCE!r}")
        preprocess = str(extra.get("preprocess", "none"))
        if preprocess not in PREPROCESSING:
            raise ValueError(f"{where}: unknown preprocess {preprocess!r}")
        R = _rotation_matrix(
            extra["primary_to_reference_rotation"][cam], f"{where} primary_to_reference_rotation.{cam}"
        )
        references.append(
            {
                "name": name,
                "lighting": extra.get("lighting"),
                "frame": resolve_repo_path(extra["frames"][cam], root),
                "preprocess": preprocess,
                "primary_to_reference": rotation_homography(R, P),
            }
        )
    return references


def load_ground(ground_path: Path, root: Path | None = None) -> Dict[str, Any]:
    """Load a ground registry entry and the reference calibration it points to."""
    ground = yaml.safe_load(Path(ground_path).read_text())
    calibration_path = resolve_repo_path(ground["reference_calibration"], root)
    calibration = yaml.safe_load(calibration_path.read_text())
    cameras = {}
    for cam, key in CAMERAS.items():
        block = calibration[key]
        image_points = np.asarray(block["image_points"], dtype=np.float64)
        field_points = np.asarray(block["field_points_m"], dtype=np.float64)
        H, _ = cv2.findHomography(image_points, field_points, 0)
        support = np.asarray(block.get("support_image_points") or block["image_points"], dtype=np.float64)
        intrinsics = load_camera_intrinsics(resolve_repo_path(ground["camera_intrinsics"], root), cam)
        P = make_image_point_transform("fisheye", dict(intrinsics)).P
        cameras[cam] = {
            "H_ref": H / H[2, 2],
            "support_ref": support,
            "reference_frame": resolve_repo_path(ground["reference_frames"][cam], root),
            "intrinsics": intrinsics,
            "references": _references(ground, cam, P, root),
        }
    return {
        "ground": ground,
        "calibration": calibration,
        "calibration_path": calibration_path,
        "cameras": cameras,
        "root": root or _repo_root(),
    }


def video_timing(video: Path) -> tuple[float, float | None]:
    """(fps, duration in seconds) exactly as ``window_backgrounds`` reads them; duration None if unreadable."""
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            return 30.0, None
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        return float(fps), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) / fps
    finally:
        capture.release()


def pose_time_s(start_s: float, duration_s: float | None, span_s: float = SAMPLE_SPAN_S) -> float:
    """When a window's pose was measured: the middle of the frames its background was sampled from."""
    span = span_s if duration_s is None else min(span_s, max(duration_s - start_s - 0.1, 0.0))
    return float(start_s + span / 2.0)


def window_backgrounds(video: Path, window_s: float, frames_per_window: int = 9, span_s: float = SAMPLE_SPAN_S):
    """Yield (start_s, median background) per window; the median removes moving players."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps
    starts = list(np.arange(0.0, max(duration - 1.0, 0.0) + 1e-9, window_s)) or [0.0]
    for start in starts:
        span = min(span_s, max(duration - start - 0.1, 0.0))
        indices = np.linspace(start * fps, (start + span) * fps, frames_per_window).astype(int)
        frames = []
        for index in sorted(set(int(min(i, total - 1)) for i in indices)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(frame)
        if frames:
            yield float(start), np.median(np.stack(frames), axis=0).astype(np.uint8)
    capture.release()


def _map(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(-1, 1, 2), H).reshape(-1, 2)


def camera_rotation_deg(reference_to_target: np.ndarray, P: np.ndarray) -> float:
    """Angle of the camera rotation implied by an image homography (pure-rotation model)."""
    R = np.linalg.inv(P) @ reference_to_target @ P
    R = R / np.cbrt(np.linalg.det(R))
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def covered_area_shift(reference_to_target: np.ndarray, H_ref: np.ndarray, support_ref: np.ndarray) -> np.ndarray:
    """Metres a stale reference calibration would be off, at each reference support point."""
    in_target = _map(support_ref, reference_to_target)
    stale = _map(in_target, H_ref)
    truth = _map(support_ref, H_ref)
    return np.linalg.norm(stale - truth, axis=1)


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum |b_i - R a_i| for unit rays a, b (rows)."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def fit_camera_rotation(
    reference_px: np.ndarray, target_px: np.ndarray, P: np.ndarray, *, inlier_px: float, iterations: int = 800
) -> Dict[str, Any]:
    """Fit the pure camera rotation between two views of a fixed mount (RANSAC on 2-ray samples).

    A camera on a fixed pole turns; its optical centre moves millimetres against a scene 15+ m away.
    Three parameters are well conditioned even when matches cluster in the background, and a
    different mount position shows up as a poor fit rather than a confidently wrong warp.
    """
    Pinv = np.linalg.inv(P)

    def rays(px):
        r = np.c_[px, np.ones(len(px))] @ Pinv.T
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def residual(R):
        q = (a @ R.T) @ P.T
        return np.linalg.norm(q[:, :2] / q[:, 2:3] - target_px, axis=1)

    # macOS Accelerate raises spurious floating-point flags inside small matmuls; results are checked below.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        a, b = rays(reference_px), rays(target_px)
        rng = np.random.default_rng(0)
        best = np.zeros(len(a), dtype=bool)
        for _ in range(iterations):
            i, j = rng.choice(len(a), size=2, replace=False)
            inliers = residual(_kabsch(a[[i, j]], b[[i, j]])) < inlier_px
            if inliers.sum() > best.sum():
                best = inliers
        R = np.eye(3)
        for _ in range(3):  # refine on the consensus set
            if best.sum() < 3:
                break
            R = _kabsch(a[best], b[best])
            best = residual(R) < inlier_px
        errors = residual(R)
    if not (np.isfinite(R).all() and np.isfinite(errors[best]).all()):
        raise FloatingPointError("Camera rotation fit produced non-finite values")
    return {"R": R, "inliers": best, "errors_px": errors}


def check_window(
    reference_und: np.ndarray,
    reference_features,
    target_und: np.ndarray,
    camera: Mapping[str, Any],
    P: np.ndarray,
    thresholds: DriftGateThresholds,
    *,
    primary_to_reference: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Match one window against one reference. With ``primary_to_reference`` (another lighting's
    reference), the measured motion is carried back to the primary pose, so every number below is
    relative to the primary reference whichever frame was matched."""
    # The research registration supplies mutual ratio-test matches; the motion model is ours.
    matches = register_undistorted_images(
        reference_und,
        target_und,
        thresholds=RegistrationThresholds(min_good_matches=4, min_inliers=4),
        reference_features=reference_features,
    )
    if matches.get("reference_points") is None or len(matches["reference_points"]) < thresholds.min_inliers:
        return {"status": NOT_VERIFIED, "registration_reasons": ["too_few_matches"], "inliers": 0}
    ref_px = np.asarray(matches["reference_points"], dtype=np.float64)
    tgt_px = np.asarray(matches["target_points"], dtype=np.float64)
    fit = fit_camera_rotation(ref_px, tgt_px, P, inlier_px=thresholds.max_median_reprojection_px * 2)
    inliers = fit["inliers"]
    ratio = float(inliers.mean())
    median_px = float(np.median(fit["errors_px"][inliers])) if inliers.any() else float("inf")
    hull = cv2.convexHull(tgt_px[inliers].astype(np.float32)) if inliers.sum() >= 3 else None
    hull_fraction = (
        float(cv2.contourArea(hull)) / (target_und.shape[0] * target_und.shape[1]) if hull is not None else 0.0
    )
    reasons = []
    if inliers.sum() < thresholds.min_inliers:
        reasons.append("too_few_inliers")
    if ratio < thresholds.min_inlier_ratio:
        reasons.append("low_inlier_ratio")
    if median_px > thresholds.max_median_reprojection_px:
        reasons.append("poor_rotation_fit")
    if hull_fraction < thresholds.min_inlier_hull_fraction:
        reasons.append("matches_too_concentrated")
    out: Dict[str, Any] = {
        "model": "camera_rotation",
        "registration_accepted": not reasons,
        "registration_reasons": reasons,
        "matches": int(len(ref_px)),
        "inliers": int(inliers.sum()),
        "inlier_ratio": round(ratio, 4),
        "median_reprojection_px": round(median_px, 4),
        "inlier_hull_fraction": round(hull_fraction, 4),
    }
    if reasons:
        out["status"] = NOT_VERIFIED
        return out
    reference_to_target = P @ fit["R"] @ np.linalg.inv(P)
    if primary_to_reference is not None:
        reference_to_target = reference_to_target @ np.asarray(primary_to_reference, dtype=np.float64)
    reference_to_target = reference_to_target / reference_to_target[2, 2]
    shift = covered_area_shift(reference_to_target, camera["H_ref"], camera["support_ref"])
    out.update(
        {
            "covered_area_shift_m": {
                "mean": round(float(shift.mean()), 4),
                "p90": round(float(np.percentile(shift, 90)), 4),
                "max": round(float(shift.max()), 4),
            },
            "camera_rotation_deg": round(camera_rotation_deg(reference_to_target, P), 4),
            "status": UNCHANGED if np.percentile(shift, 90) <= thresholds.reuse_p90_m else CORRECTED,
            "reference_to_target": reference_to_target.tolist(),
        }
    )
    return out


def prepare_references(camera: Mapping[str, Any], detector: Any) -> List[Dict[str, Any]]:
    """Undistort, preprocess and describe each reference frame of one camera once per game."""
    prepared = []
    for reference in camera["references"]:
        raw = cv2.imread(str(reference["frame"]))
        if raw is None:
            raise FileNotFoundError(f"reference frame {reference['frame']} ({reference['name']}) could not be read")
        image = preprocess_image(undistort_image(raw, camera["intrinsics"]), reference["preprocess"])
        prepared.append(dict(reference, image=image, features=_detect_features(image, detector, None)))
    return prepared


def check_window_references(
    target_und: np.ndarray,
    references: Sequence[Mapping[str, Any]],
    camera: Mapping[str, Any],
    P: np.ndarray,
    thresholds: DriftGateThresholds,
) -> Dict[str, Any]:
    """The primary reference first; the others only when it cannot verify the window, so a ground
    without extra references, and every daylight window, is decided exactly as before."""
    not_verified: Dict[str, List[str]] = {}
    first: Dict[str, Any] | None = None
    for reference in references:
        result = check_window(
            reference["image"],
            reference["features"],
            preprocess_image(target_und, reference["preprocess"]),
            camera,
            P,
            thresholds,
            primary_to_reference=reference["primary_to_reference"],
        )
        if result["status"] != NOT_VERIFIED:
            result["reference"] = reference["name"]
            if not_verified:
                result["references_not_verified"] = not_verified
            return result
        not_verified[reference["name"]] = list(result.get("registration_reasons", []))
        if first is None:
            first = result
    if first is None:
        raise ValueError("a camera needs at least its primary reference")
    if len(references) > 1:
        first["references_not_verified"] = not_verified
    return first


def _pose_fields(windows: List[Dict[str, Any]], camera: Mapping[str, Any]) -> List[np.ndarray]:
    """Each window's pose seen through the reference calibration, at the reference support points."""
    support = camera["support_ref"]
    return [_map(_map(support, np.asarray(w["reference_to_target"])), camera["H_ref"]) for w in windows]


def _pose_distance_p90(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.percentile(np.linalg.norm(a - b, axis=1), 90))


def _medoid_window(windows: List[Dict[str, Any]], camera: Mapping[str, Any]) -> tuple[int, float]:
    """Pick the window pose closest to all others; return its index and the worst spread (p90, m)."""
    fields = _pose_fields(windows, camera)
    spread = np.zeros((len(fields), len(fields)))
    for i in range(len(fields)):
        for j in range(len(fields)):
            spread[i, j] = _pose_distance_p90(fields[i], fields[j])
    best = int(np.argmin(spread.max(axis=1)))
    return best, float(spread[best].max())


def _window_steps(windows: List[Dict[str, Any]], camera: Mapping[str, Any]) -> List[float]:
    """How far the pose moved between each pair of consecutive windows (p90 metres)."""
    fields = _pose_fields(windows, camera)
    return [_pose_distance_p90(fields[i], fields[i + 1]) for i in range(len(fields) - 1)]


def run_gate(
    ground_path: Path,
    videos: Mapping[str, Path],
    *,
    window_s: float = 120.0,
    thresholds: DriftGateThresholds | None = None,
    max_windows: int | None = None,
) -> Dict[str, Any]:
    limits = thresholds or DriftGateThresholds()
    ground = load_ground(ground_path)
    detector, _ = _make_detector("sift")
    cameras_out: Dict[str, Any] = {}
    for cam, camera in ground["cameras"].items():
        P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
        references = prepare_references(camera, detector)
        fps, duration_s = video_timing(Path(videos[cam]))
        windows = []
        for count, (start_s, background) in enumerate(window_backgrounds(Path(videos[cam]), window_s)):
            if max_windows is not None and count >= max_windows:
                break
            result = check_window_references(
                undistort_image(background, camera["intrinsics"]),
                references,
                camera,
                P,
                limits,
            )
            result["window_start_s"] = start_s
            result["pose_time_s"] = round(pose_time_s(start_s, duration_s), 3)
            windows.append(result)
        statuses = {w["status"] for w in windows}
        if not windows or NOT_VERIFIED in statuses:
            decision = NOT_VERIFIED
        elif statuses == {UNCHANGED}:
            decision = UNCHANGED
        else:
            decision = CORRECTED
        summary: Dict[str, Any] = {"decision": decision, "fps": fps, "windows": windows}
        verified = [w for w in windows if w["status"] != NOT_VERIFIED]
        if decision == CORRECTED and verified:
            index, spread = _medoid_window(verified, camera)
            summary["game_pose_window_start_s"] = verified[index]["window_start_s"]
            summary["game_reference_to_target"] = verified[index]["reference_to_target"]
            summary["within_game_spread_p90_m"] = round(spread, 4)
        if verified:
            summary["max_covered_area_shift_p90_m"] = max(w["covered_area_shift_m"]["p90"] for w in verified)
        if decision != NOT_VERIFIED:
            # Every window has a pose: how far it moved between consecutive windows (per_window_pose_inheritance).
            steps = _window_steps(windows, camera)
            for window, step in zip(windows[1:], steps):
                window["step_from_previous_p90_m"] = round(step, 4)
            summary["max_window_step_p90_m"] = round(max(steps), 4) if steps else 0.0
        summary["windows_by_reference"] = {
            r["name"]: sum(1 for w in verified if w.get("reference") == r["name"]) for r in references
        }
        cameras_out[cam] = summary
    return {
        "gate_version": GATE_VERSION,
        "ground": ground["ground"].get("ground"),
        "reference_calibration": str(ground["ground"]["reference_calibration"]),
        "references": [
            {"name": r["name"], "lighting": r["lighting"], "preprocess": r["preprocess"]}
            for r in ground["cameras"]["cam0"]["references"]
        ],
        "thresholds": asdict(limits),
        "window_s": window_s,
        "cameras": cameras_out,
        "_ground": ground,
    }


def inheritance_eligibility(
    info: Mapping[str, Any], thresholds: Mapping[str, Any], policy: str = INHERITANCE_POLICY
) -> Dict[str, Any]:
    """Whether one camera's pose may keep the reference's held-out validation under ``policy``.

    ``corrected_pose_inheritance`` projects the whole game with one pose, so the pose must be steady over the
    game. ``per_window_pose_inheritance`` projects each frame with the pose measured around it, so only the
    step between consecutive windows has to stay within the same limit.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown inheritance policy {policy!r}")
    limits = DriftGateThresholds(
        **{k: v for k, v in dict(thresholds).items() if k in DriftGateThresholds.__dataclass_fields__}
    )
    decision = info.get("decision")
    if decision == UNCHANGED:
        return {"eligible": True, "reasons": [], "decision": decision}
    reasons = []
    if decision != CORRECTED:
        reasons.append("pose_not_verified")
    else:
        shift = info.get("max_covered_area_shift_p90_m")
        if policy == SCHEDULE_POLICY:
            step = info.get("max_window_step_p90_m")
            if step is None or step > limits.steady_p90_m:
                reasons.append(f"moved_between_windows (step p90 {step} m > {limits.steady_p90_m} m)")
        else:
            spread = info.get("within_game_spread_p90_m")
            if spread is None or spread > limits.steady_p90_m:
                reasons.append(f"not_steady_within_game (spread p90 {spread} m > {limits.steady_p90_m} m)")
        if shift is None or shift > limits.max_inherited_shift_p90_m:
            reasons.append(f"correction_too_large (p90 {shift} m > {limits.max_inherited_shift_p90_m} m)")
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "decision": decision,
        "within_game_spread_p90_m": info.get("within_game_spread_p90_m"),
        **({"max_window_step_p90_m": info.get("max_window_step_p90_m")} if policy == SCHEDULE_POLICY else {}),
        "max_covered_area_shift_p90_m": info.get("max_covered_area_shift_p90_m"),
    }


def game_calibration(gate: Mapping[str, Any], policy: str = INHERITANCE_POLICY) -> Dict[str, Any]:
    """The calibration YAML this game should use, with the pose check recorded inside it.

    A corrected camera's points are re-aimed to its game pose (the medoid window). Under
    ``per_window_pose_inheritance`` that is the base pose each frame's own pose is applied on top of.
    """
    ground = gate["_ground"]
    payload = copy.deepcopy(ground["calibration"])
    decisions = {cam: info["decision"] for cam, info in gate["cameras"].items()}
    for cam, info in gate["cameras"].items():
        if info["decision"] != CORRECTED:
            continue
        reference_to_target = np.asarray(info["game_reference_to_target"])
        block = payload[CAMERAS[cam]]
        block["image_points"] = [
            [round(float(x), 4), round(float(y), 4)]
            for x, y in _map(np.asarray(block["image_points"]), reference_to_target)
        ]
        block["support_image_points"] = [
            [round(float(x), 2), round(float(y), 2)]
            for x, y in _map(ground["cameras"][cam]["support_ref"], reference_to_target)
        ]
    evidence = payload.get("calibration_evidence", {})
    eligibility = {
        cam: inheritance_eligibility(info, gate["thresholds"], policy) for cam, info in gate["cameras"].items()
    }
    if "held_out_validation" in evidence and any(d != UNCHANGED for d in decisions.values()):
        reference_validation = evidence["held_out_validation"]
        if all(e["eligible"] for e in eligibility.values()):
            # Same validated geometry, re-aimed by a measured rotation: the reference evidence still
            # describes this game. Recorded explicitly so the inheritance is auditable.
            reference_validation["pose_inheritance"] = {
                "policy": policy,
                "decision_record": "product_pipeline/PRODUCT_DECISIONS.md",
                "per_camera": copy.deepcopy(eligibility),  # its own copy: no YAML anchors in the written file
            }
        else:
            evidence["held_out_validation"] = {
                "status": "unavailable",
                "reason": (
                    "Camera pose differs from the validated reference and the correction does not qualify for "
                    f"{policy} ("
                    + "; ".join(f"{c}: {', '.join(e['reasons']) or 'ok'}" for c, e in eligibility.items())
                    + "). Re-validate with independent check points."
                ),
                "reference_held_out_validation": reference_validation,
            }
    payload["pose_check"] = {
        "gate_version": gate["gate_version"],
        "ground": gate["ground"],
        "reference_calibration": gate["reference_calibration"],
        "decisions": decisions,
        "thresholds": gate["thresholds"],
        "max_covered_area_shift_p90_m": {
            cam: info.get("max_covered_area_shift_p90_m") for cam, info in gate["cameras"].items()
        },
        "inheritance": {"policy": policy, "per_camera": eligibility},
    }
    return payload


def draw_field_grid(
    image: np.ndarray, H_image_to_field: np.ndarray, field: Mapping[str, Any], colour, thickness: int
) -> None:
    """Draw 5 m touchline-to-touchline lines plus both touchlines and halfway width, in place."""
    length = float(field["length_m"])
    width = float(field["width_m"])
    inverse = np.linalg.inv(H_image_to_field)
    lines = [[[x, 0.0], [x, width]] for x in np.arange(0.0, length + 1e-6, 5.0)] + [
        [[0.0, y], [length, y]] for y in (0.0, width / 2.0, width)
    ]
    for a, b in lines:
        pix = _map(np.linspace(a, b, 60), inverse)
        if np.isfinite(pix).all():
            cv2.polylines(image, [np.round(pix).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)


def draw_overlay(cam: str, background: np.ndarray, gate: Mapping[str, Any], out_path: Path) -> None:
    """Game background with the reference grid (red) and the corrected grid (green) drawn on it."""
    ground = gate["_ground"]
    camera = ground["cameras"][cam]
    info = gate["cameras"][cam]
    und = undistort_image(background, camera["intrinsics"])
    field = ground["calibration"]["field"]
    draw_field_grid(und, camera["H_ref"], field, (0, 0, 255), 2)
    if info["decision"] == CORRECTED:
        C = np.linalg.inv(np.asarray(info["game_reference_to_target"]))
        draw_field_grid(und, camera["H_ref"] @ C, field, (0, 220, 0), 1)
    label = (
        f"{cam}: {info['decision']} | max covered-area shift p90 {info.get('max_covered_area_shift_p90_m', 'n/a')} m"
    )
    cv2.rectangle(und, (0, 0), (und.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(
        und,
        label + " | red = reference grid, green = corrected",
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), und, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground", type=Path, required=True, help="Ground registry YAML.")
    parser.add_argument("--left-video", type=Path, required=True)
    parser.add_argument("--right-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-s", type=float, default=120.0)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--reuse-p90-m", type=float, default=DriftGateThresholds.reuse_p90_m)
    args = parser.parse_args(argv)

    thresholds = DriftGateThresholds(reuse_p90_m=args.reuse_p90_m)
    gate = run_gate(
        args.ground,
        {"cam0": args.left_video, "cam1": args.right_video},
        window_s=args.window_s,
        thresholds=thresholds,
        max_windows=args.max_windows,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "game_calibration.yaml").write_text(
        yaml.safe_dump(game_calibration(gate), sort_keys=False, width=120)
    )
    for cam, video in (("cam0", args.left_video), ("cam1", args.right_video)):
        _, background = next(window_backgrounds(video, args.window_s))
        draw_overlay(cam, background, gate, args.output_dir / f"pose_check_{cam}.jpg")
    report = {k: v for k, v in gate.items() if not k.startswith("_")}
    (args.output_dir / "pose_check_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                cam: {k: info.get(k) for k in ("decision", "max_covered_area_shift_p90_m", "within_game_spread_p90_m")}
                for cam, info in gate["cameras"].items()
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
