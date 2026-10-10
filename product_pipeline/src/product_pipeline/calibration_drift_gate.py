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
GATE_VERSION = "calibration_drift_gate/1.0.0"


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


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve(path: str | Path, root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def load_ground(ground_path: Path, root: Path | None = None) -> Dict[str, Any]:
    """Load a ground registry entry and the reference calibration it points to."""
    root = root or _repo_root()
    ground = yaml.safe_load(Path(ground_path).read_text())
    calibration_path = _resolve(ground["reference_calibration"], root)
    calibration = yaml.safe_load(calibration_path.read_text())
    cameras = {}
    for cam, key in CAMERAS.items():
        block = calibration[key]
        image_points = np.asarray(block["image_points"], dtype=np.float64)
        field_points = np.asarray(block["field_points_m"], dtype=np.float64)
        H, _ = cv2.findHomography(image_points, field_points, 0)
        support = np.asarray(block.get("support_image_points") or block["image_points"], dtype=np.float64)
        cameras[cam] = {
            "H_ref": H / H[2, 2],
            "support_ref": support,
            "reference_frame": _resolve(ground["reference_frames"][cam], root),
            "intrinsics": load_camera_intrinsics(_resolve(ground["camera_intrinsics"], root), cam),
        }
    return {
        "ground": ground,
        "calibration": calibration,
        "calibration_path": calibration_path,
        "cameras": cameras,
        "root": root,
    }


def window_backgrounds(video: Path, window_s: float, frames_per_window: int = 9, span_s: float = 24.0):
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
) -> Dict[str, Any]:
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


def _medoid_window(windows: List[Dict[str, Any]], camera: Mapping[str, Any]) -> tuple[int, float]:
    """Pick the window pose closest to all others; return its index and the worst spread (p90, m)."""
    poses = [np.asarray(w["reference_to_target"]) for w in windows]
    support = camera["support_ref"]
    fields = [_map(_map(support, H), camera["H_ref"]) for H in poses]  # stale-calibration view of each pose
    spread = np.zeros((len(poses), len(poses)))
    for i in range(len(poses)):
        for j in range(len(poses)):
            spread[i, j] = np.percentile(np.linalg.norm(fields[i] - fields[j], axis=1), 90)
    best = int(np.argmin(spread.max(axis=1)))
    return best, float(spread[best].max())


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
        reference_und = undistort_image(cv2.imread(str(camera["reference_frame"])), camera["intrinsics"])
        reference_features = _detect_features(reference_und, detector, None)
        windows = []
        for count, (start_s, background) in enumerate(window_backgrounds(Path(videos[cam]), window_s)):
            if max_windows is not None and count >= max_windows:
                break
            result = check_window(
                reference_und,
                reference_features,
                undistort_image(background, camera["intrinsics"]),
                camera,
                P,
                limits,
            )
            result["window_start_s"] = start_s
            windows.append(result)
        statuses = {w["status"] for w in windows}
        if not windows or NOT_VERIFIED in statuses:
            decision = NOT_VERIFIED
        elif statuses == {UNCHANGED}:
            decision = UNCHANGED
        else:
            decision = CORRECTED
        summary: Dict[str, Any] = {"decision": decision, "windows": windows}
        verified = [w for w in windows if w["status"] != NOT_VERIFIED]
        if decision == CORRECTED and verified:
            index, spread = _medoid_window(verified, camera)
            summary["game_pose_window_start_s"] = verified[index]["window_start_s"]
            summary["game_reference_to_target"] = verified[index]["reference_to_target"]
            summary["within_game_spread_p90_m"] = round(spread, 4)
        if verified:
            summary["max_covered_area_shift_p90_m"] = max(w["covered_area_shift_m"]["p90"] for w in verified)
        cameras_out[cam] = summary
    return {
        "gate_version": GATE_VERSION,
        "ground": ground["ground"].get("ground"),
        "reference_calibration": str(ground["calibration_path"].relative_to(ground["root"])),
        "thresholds": asdict(limits),
        "window_s": window_s,
        "cameras": cameras_out,
        "_ground": ground,
    }


def inheritance_eligibility(info: Mapping[str, Any], thresholds: Mapping[str, Any]) -> Dict[str, Any]:
    """Whether one camera's pose may keep the reference's held-out validation."""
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
        spread = info.get("within_game_spread_p90_m")
        shift = info.get("max_covered_area_shift_p90_m")
        if spread is None or spread > limits.steady_p90_m:
            reasons.append(f"not_steady_within_game (spread p90 {spread} m > {limits.steady_p90_m} m)")
        if shift is None or shift > limits.max_inherited_shift_p90_m:
            reasons.append(f"correction_too_large (p90 {shift} m > {limits.max_inherited_shift_p90_m} m)")
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "decision": decision,
        "within_game_spread_p90_m": info.get("within_game_spread_p90_m"),
        "max_covered_area_shift_p90_m": info.get("max_covered_area_shift_p90_m"),
    }


def game_calibration(gate: Mapping[str, Any]) -> Dict[str, Any]:
    """The calibration YAML this game should use, with the pose check recorded inside it."""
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
    eligibility = {cam: inheritance_eligibility(info, gate["thresholds"]) for cam, info in gate["cameras"].items()}
    if "held_out_validation" in evidence and any(d != UNCHANGED for d in decisions.values()):
        reference_validation = evidence["held_out_validation"]
        if all(e["eligible"] for e in eligibility.values()):
            # Same validated geometry, re-aimed by a measured rotation: the reference evidence still
            # describes this game. Recorded explicitly so the inheritance is auditable.
            reference_validation["pose_inheritance"] = {
                "policy": INHERITANCE_POLICY,
                "decision_record": "product_pipeline/PRODUCT_DECISIONS.md",
                "per_camera": eligibility,
            }
        else:
            evidence["held_out_validation"] = {
                "status": "unavailable",
                "reason": (
                    "Camera pose differs from the validated reference and the correction does not qualify for "
                    f"{INHERITANCE_POLICY} ("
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
        "inheritance": {"policy": INHERITANCE_POLICY, "per_camera": eligibility},
    }
    return payload


def draw_overlay(cam: str, background: np.ndarray, gate: Mapping[str, Any], out_path: Path) -> None:
    """Game background with the reference grid (red) and the corrected grid (green) drawn on it."""
    ground = gate["_ground"]
    camera = ground["cameras"][cam]
    info = gate["cameras"][cam]
    und = undistort_image(background, camera["intrinsics"])
    length = float(ground["calibration"]["field"]["length_m"])
    width = float(ground["calibration"]["field"]["width_m"])

    def grid(H_image_to_field: np.ndarray, colour, thickness):
        inverse = np.linalg.inv(H_image_to_field)
        lines = [[[x, 0.0], [x, width]] for x in np.arange(0.0, length + 1e-6, 5.0)] + [
            [[0.0, y], [length, y]] for y in (0.0, width / 2.0, width)
        ]
        for a, b in lines:
            pts = np.linspace(a, b, 60)
            pix = _map(pts, inverse)
            if np.isfinite(pix).all():
                cv2.polylines(und, [np.round(pix).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)

    grid(camera["H_ref"], (0, 0, 255), 2)
    if info["decision"] == CORRECTED:
        C = np.linalg.inv(np.asarray(info["game_reference_to_target"]))
        grid(camera["H_ref"] @ C, (0, 220, 0), 1)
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
