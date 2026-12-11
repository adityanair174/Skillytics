"""Per-run pose check: a calibration's held-out evidence counts for a match only in the pose it was measured in.

Held-out evidence describes a calibration at one camera pose: the ground's reference
(``calibration/grounds/*.yaml``: reference calibration + empty-pitch reference frames). Cameras are fixed
per ground but the mount creeps, so before a run reports ``held_out_validated`` it checks its own two
videos against that reference with the drift gate (``calibration_drift_gate``, ADR-0008):

* The run's ground is the registry entry whose reference calibration this is: the same content, apart
  from a ``pose_check`` block, so the gate's own ``game_calibration.yaml`` binds too. A corrected game
  calibration binds with its re-aimed points and ``pose_inheritance`` record masked. Cloud jobs get a byte
  copy of the tracked file (``ground_ingest publish-ground``), so they bind.
* Every camera ``unchanged`` (covered-area shift p90 <= 0.25 m): the evidence counts and the run projects
  with the calibration it was given.
* Some camera ``corrected`` and every camera qualifying under ``corrected_pose_inheritance/1.0.0`` (steady
  within the game, correction under 2 m): the run projects with the gate's game calibration (the reference
  re-aimed by the measured rotation), which inherits the evidence. The corrected points live in the
  ground's undistorted image space, so the run's lens model for a corrected camera must be the ground's.
* A run given a corrected game calibration projects with it, and it counts only when this run's cameras
  qualify and each camera's given pose is within 0.25 m (p90, the gate's reuse tolerance) of the pose this
  run measures.
* Per-window pose (``per_window_pose_inheritance/1.0.0``, proposed 2026-12-12): switched on by
  ``per_window_pose: true`` in the ground entry, or for one run by ``per_window_pose=True``. A moved camera
  then qualifies when consecutive windows are within 0.25 m of each other (instead of the whole game), and the
  run projects each frame with the pose measured around its own time (``pose_schedule``), on top of the same
  game calibration. The schedule is recorded here (``pose_schedule``) and in ``pose_check/pose_schedule.json``.
  A given corrected game calibration is never scheduled: its single pose is what the run projects with.
* Anything else fails closed: no ground entry, two entries, a camera that moved and does not qualify, a lens
  mismatch, a gate error. The run projects with the calibration it was given; the held-out block is
  replaced by ``status: unavailable`` with the reason, so metres-based metrics stay withheld.

Calibrations that claim no held-out evidence are not checked: there is nothing to keep or withdraw.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from .calibration_evidence import EVIDENCE_KEY, HELD_OUT_AVAILABLE, HELD_OUT_UNAVAILABLE, resolve_repo_path

POSE_CHECK_VERSION = "run_pose_check/1.2.0"
REGISTRY = "product_pipeline/calibration/grounds"
NOT_REQUIRED = "not_required"
PASSED = "passed"
FAILED = "failed"
# Which calibration the run projected with: the file it was given, or the gate's corrected game calibration.
PROJECTION_GIVEN = "given"
PROJECTION_CORRECTED = "corrected"
# Where run_game writes the check's outputs, relative to its output directory.
RUN_SUBDIR = "pose_check"
GAME_CALIBRATION = "game_calibration.yaml"
POSE_SCHEDULE = "pose_schedule.json"
# Which pose a camera was projected with: the given calibration, the game pose, or a pose per window.
PROJECTED_PER_WINDOW = "per_window"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reaimed_blocks(payload: Mapping[str, Any]) -> List[str]:
    """Calibration blocks a drift gate re-aimed in this payload (its ``pose_check`` decisions say corrected)."""
    from .calibration_drift_gate import CAMERAS, CORRECTED

    decisions = (payload.get("pose_check") or {}).get("decisions") or {}
    return sorted(CAMERAS[cam] for cam, decision in decisions.items() if cam in CAMERAS and decision == CORRECTED)


def _comparable(payload: Mapping[str, Any], reaimed_blocks: Sequence[str]) -> Dict[str, Any]:
    """The payload without a gate's own additions: its pose_check block, re-aimed points, pose_inheritance."""
    content = copy.deepcopy({key: value for key, value in payload.items() if key != "pose_check"})
    for block in reaimed_blocks:
        if isinstance(content.get(block), dict):
            content[block].pop("image_points", None)
            content[block].pop("support_image_points", None)
    held_out = (content.get(EVIDENCE_KEY) or {}).get("held_out_validation")
    if reaimed_blocks and isinstance(held_out, dict):
        held_out.pop("pose_inheritance", None)
    return content


def find_grounds(calibration_path: Path, registry_dir: Optional[Path] = None) -> List[Path]:
    """Registry entries whose reference calibration this is (same content, or the gate's game calibration of it)."""
    registry = Path(registry_dir) if registry_dir is not None else resolve_repo_path(REGISTRY)
    payload = yaml.safe_load(Path(calibration_path).read_text(encoding="utf-8")) or {}
    reaimed = _reaimed_blocks(payload)
    target = _comparable(payload, reaimed)
    matches = []
    for entry_path in sorted(registry.glob("*.yaml")):
        entry = yaml.safe_load(entry_path.read_text(encoding="utf-8")) or {}
        reference = entry.get("reference_calibration")
        if not reference or not entry.get("reference_frames"):
            continue  # no reference frames, no pose to check against
        reference_path = resolve_repo_path(str(reference))
        if not reference_path.is_file():
            continue
        reference_payload = yaml.safe_load(reference_path.read_text(encoding="utf-8")) or {}
        if _comparable(reference_payload, reaimed) == target:
            matches.append(entry_path)
    return matches


def _claims_held_out(points_payload: Mapping[str, Any]) -> bool:
    evidence = points_payload.get(EVIDENCE_KEY)
    held_out = evidence.get("held_out_validation") if isinstance(evidence, Mapping) else None
    return isinstance(held_out, Mapping) and str(held_out.get("status", "")).strip() == HELD_OUT_AVAILABLE


def projected_calibration_file(record: Optional[Mapping[str, Any]], given: Path, run_dir: Optional[Path]) -> Path:
    """The calibration file a run projected with: the file it was given, or the corrected one it wrote.

    Without the run directory the corrected file cannot be found; the given file then fails the record's
    checksum in ``apply_pose_check``, so the evidence is withdrawn rather than misattributed.
    """
    if (record or {}).get("projection") == PROJECTION_CORRECTED and run_dir is not None:
        return Path(run_dir) / RUN_SUBDIR / GAME_CALIBRATION
    return Path(given)


def apply_pose_check(
    points_payload: Mapping[str, Any], record: Optional[Mapping[str, Any]], calibration_sha256: Optional[str] = None
) -> Dict[str, Any]:
    """The calibration payload with its held-out evidence kept only if ``record`` passed for this file.

    Also used by reruns, which re-solve the calibration a run projected with (``projected_calibration_file``):
    a record for another file (``calibration_sha256`` differs) or no record at all withdraws the evidence.
    """
    payload = copy.deepcopy(dict(points_payload))
    if not _claims_held_out(payload):
        return payload
    projected_sha = (
        record.get("projection_calibration_sha256")
        if record is not None and record.get("projection") == PROJECTION_CORRECTED
        else (record or {}).get("calibration_sha256")
    )
    if record is None:
        reason = "no pose check was recorded for this run"
    elif calibration_sha256 is not None and projected_sha != calibration_sha256:
        reason = "the recorded pose check was made for a different calibration file"
    elif record.get("status") == PASSED:
        return payload
    else:
        reason = "; ".join(record.get("reasons") or []) or "the pose check did not pass"
    evidence = payload[EVIDENCE_KEY]
    evidence["held_out_validation"] = {
        "status": HELD_OUT_UNAVAILABLE,
        "reason": (
            f"Per-run pose check ({POSE_CHECK_VERSION}) did not pass: {reason}. The held-out evidence "
            "describes the ground's reference camera pose, not this match."
        ),
        "reference_held_out_validation": evidence["held_out_validation"],
    }
    return payload


def _camera_reasons(gate: Mapping[str, Any], eligibility: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Why each camera's pose cannot carry the evidence (none for unchanged or qualifying cameras)."""
    from .calibration_drift_gate import CORRECTED, UNCHANGED

    reasons = []
    for cam, info in gate["cameras"].items():
        decision = info.get("decision")
        if decision == UNCHANGED or (decision == CORRECTED and eligibility[cam]["eligible"]):
            continue
        if decision == CORRECTED:
            reasons.append(
                f"{cam} moved (covered-area shift p90 up to {info.get('max_covered_area_shift_p90_m')} m; "
                f"{', '.join(eligibility[cam]['reasons'])})"
            )
        else:
            reasons.append(f"{cam} pose not verified (registration too weak in at least one window)")
    return reasons


def _lens_reasons(
    gate: Mapping[str, Any], cams: Sequence[str], image_point_transforms: Optional[Mapping[str, Any]]
) -> List[str]:
    """Corrected points live in the ground's undistorted space: the run must undistort exactly as the ground does."""
    from .calibration_drift_gate import CAMERAS
    from .metric_projection import make_image_point_transform

    if not cams:
        return []
    if image_point_transforms is None:
        return [f"{', '.join(cams)}: the run gave no lens model, so a corrected pose cannot be applied"]
    reasons = []
    for cam in cams:
        run = image_point_transforms.get(CAMERAS[cam])
        ground = make_image_point_transform("fisheye", dict(gate["_ground"]["cameras"][cam]["intrinsics"]))
        same = (
            run is not None
            and run.mode == ground.mode
            and all(
                np.allclose(np.ravel(getattr(run, name)), np.ravel(getattr(ground, name)), rtol=1e-9, atol=1e-9)
                for name in ("K", "dist", "P")
            )
        )
        if not same:
            reasons.append(
                f"{cam}: this run's lens model ({getattr(run, 'mode', None)}) is not the ground's fisheye model, "
                "so the corrected pose does not apply"
            )
    return reasons


def _given_pose_offsets(points_payload: Mapping[str, Any], gate: Mapping[str, Any]) -> Dict[str, float]:
    """Per camera, metres (p90 at the reference support points) between the given pose and this run's pose."""
    import cv2

    from .calibration_drift_gate import CAMERAS, CORRECTED, _map

    offsets = {}
    for cam, info in gate["cameras"].items():
        camera = gate["_ground"]["cameras"][cam]
        block = points_payload[CAMERAS[cam]]
        given, _ = cv2.findHomography(
            np.asarray(block["image_points"], dtype=np.float64),
            np.asarray(block["field_points_m"], dtype=np.float64),
            0,
        )
        to_target = np.asarray(info["game_reference_to_target"]) if info["decision"] == CORRECTED else np.eye(3)
        support_now = _map(camera["support_ref"], to_target)
        truth = _map(camera["support_ref"], camera["H_ref"])
        offsets[cam] = round(float(np.percentile(np.linalg.norm(_map(support_now, given) - truth, axis=1), 90)), 4)
    return offsets


def _game_calibration_text(gate: Mapping[str, Any], policy: Optional[str] = None) -> str:
    from .calibration_drift_gate import INHERITANCE_POLICY, game_calibration

    return yaml.safe_dump(game_calibration(gate, policy or INHERITANCE_POLICY), sort_keys=False, width=120)


def ground_per_window_pose(ground_path: Path) -> bool:
    """Whether a ground entry switches per-window pose on (``per_window_pose: true``); off by default."""
    value = (yaml.safe_load(Path(ground_path).read_text(encoding="utf-8")) or {}).get("per_window_pose", False)
    if not isinstance(value, bool):
        raise ValueError(f"{ground_path}: per_window_pose must be true or false")
    return value


def _pose_schedules(gate: Mapping[str, Any], cams: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    from .metric_projection import make_image_point_transform
    from .pose_schedule import camera_schedule

    return {
        cam: camera_schedule(
            gate["cameras"][cam],
            make_image_point_transform("fisheye", dict(gate["_ground"]["cameras"][cam]["intrinsics"])).P,
        )
        for cam in cams
    }


def _write_outputs(
    gate: Mapping[str, Any],
    game_calibration_text: str,
    videos: Mapping[str, Path],
    out_dir: Path,
    schedules: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    from .calibration_drift_gate import draw_overlay, window_backgrounds

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {k: v for k, v in gate.items() if not k.startswith("_")}
    paths = {
        "report": out_dir / "pose_check_report.json",
        "game_calibration": out_dir / GAME_CALIBRATION,
    }
    paths["report"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    paths["game_calibration"].write_text(game_calibration_text, encoding="utf-8")
    if schedules:
        paths["pose_schedule"] = out_dir / POSE_SCHEDULE
        paths["pose_schedule"].write_text(json.dumps(schedules, indent=2) + "\n", encoding="utf-8")
    for cam, video in videos.items():
        _, background = next(window_backgrounds(Path(video), float(gate["window_s"])))
        paths[f"overlay_{cam}"] = out_dir / f"pose_check_{cam}.jpg"
        draw_overlay(cam, background, gate, paths[f"overlay_{cam}"])
    return {name: str(path) for name, path in paths.items()}


def check_run_pose(
    points_payload: Mapping[str, Any],
    calibration_path: Path,
    videos: Mapping[str, Path],
    *,
    out_dir: Optional[Path] = None,
    registry_dir: Optional[Path] = None,
    window_s: float = 120.0,
    image_point_transforms: Optional[Mapping[str, Any]] = None,
    per_window_pose: Optional[bool] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Check this run's cameras against its calibration's ground; return (payload to project with, record).

    ``videos`` maps the ground's cameras to this run's files: ``{"cam0": left_video, "cam1": right_video}``.
    ``image_point_transforms`` is the run's own lens model per calibration block (``left_camera``,
    ``right_camera``), resolved from the given calibration before anything is swapped; without it a corrected
    pose is never applied. ``per_window_pose`` overrides the ground entry's switch for this run (None: the
    ground decides). The record goes into the run manifest (``distance_quality.calibration_pose_check``).
    """
    started = time.time()
    record: Dict[str, Any] = {
        "version": POSE_CHECK_VERSION,
        "calibration_sha256": file_sha256(calibration_path),
        "projection": PROJECTION_GIVEN,
    }
    if not _claims_held_out(points_payload):
        record.update({"status": NOT_REQUIRED, "reasons": ["the calibration claims no held-out validation"]})
        return copy.deepcopy(dict(points_payload)), record

    grounds = find_grounds(calibration_path, registry_dir)
    record["ground_entries"] = [str(path) for path in grounds]
    if len(grounds) != 1:
        record.update(
            {
                "status": FAILED,
                "reasons": [
                    "no ground entry holds this calibration as its reference"
                    if not grounds
                    else "several ground entries hold this calibration; the reference pose is ambiguous"
                ],
            }
        )
        return apply_pose_check(points_payload, record), record

    projected: Optional[Dict[str, Any]] = None
    schedules: Dict[str, Dict[str, Any]] = {}
    policy = None
    try:
        from .calibration_drift_gate import (
            CAMERAS,
            CORRECTED,
            INHERITANCE_POLICY,
            SCHEDULE_POLICY,
            inheritance_eligibility,
            run_gate,
        )

        switched_on = ground_per_window_pose(grounds[0]) if per_window_pose is None else bool(per_window_pose)
        reaimed = [cam for cam, block in CAMERAS.items() if block in _reaimed_blocks(points_payload)]
        # A given corrected calibration is projected with its one pose, so it is judged by the one-pose policy.
        policy = SCHEDULE_POLICY if switched_on and not reaimed else INHERITANCE_POLICY
        record["per_window_pose"] = {
            "switched_on": switched_on,
            "by": "ground" if per_window_pose is None else "run",
            "inheritance_policy": policy,
        }
        gate = run_gate(grounds[0], videos, window_s=window_s)
        eligibility = {
            cam: inheritance_eligibility(info, gate["thresholds"], policy) for cam, info in gate["cameras"].items()
        }
        reasons = _camera_reasons(gate, eligibility)
        if set(gate["cameras"]) != set(videos):
            reasons.append(f"the gate checked {sorted(gate['cameras'])}, the run has {sorted(videos)}")
        moved = [cam for cam, info in gate["cameras"].items() if info["decision"] == CORRECTED]
        offsets: Dict[str, float] = {}
        if not reasons:
            reasons += _lens_reasons(gate, sorted(set(moved) | set(reaimed)), image_point_transforms)
        if not reasons and reaimed:
            # A corrected game calibration was given: it counts only for footage in the pose it was re-aimed to.
            offsets = _given_pose_offsets(points_payload, gate)
            limit = float(gate["thresholds"].get("reuse_p90_m", 0.25))
            reasons += [
                f"{cam}: the given calibration is {offset} m (p90) from this run's pose (limit {limit} m)"
                for cam, offset in offsets.items()
                if offset > limit
            ]
        game_calibration_text = None
        if not reasons and moved and not reaimed:
            # Projecting the parsed text keeps the run identical to a re-solve of the file it writes.
            game_calibration_text = _game_calibration_text(gate, policy)
            if policy == SCHEDULE_POLICY:
                schedules = _pose_schedules(gate, moved)
            projected = yaml.safe_load(game_calibration_text)
            record["projection"] = PROJECTION_CORRECTED
            record["projection_calibration_sha256"] = hashlib.sha256(game_calibration_text.encode("utf-8")).hexdigest()
            if schedules:
                record["pose_schedule"] = schedules
        record.update(
            {
                "status": PASSED if not reasons else FAILED,
                "reasons": reasons,
                "ground": gate["ground"],
                "gate_version": gate["gate_version"],
                "window_s": window_s,
                "per_camera": {
                    cam: {
                        "decision": info["decision"],
                        "windows": len(info["windows"]),
                        "max_covered_area_shift_p90_m": info.get("max_covered_area_shift_p90_m"),
                        "within_game_spread_p90_m": info.get("within_game_spread_p90_m"),
                        **(
                            {"max_window_step_p90_m": info.get("max_window_step_p90_m")}
                            if policy == SCHEDULE_POLICY
                            else {}
                        ),
                        "corrected_pose_would_inherit": eligibility[cam]["eligible"],
                        "projected_pose": (
                            PROJECTED_PER_WINDOW
                            if cam in schedules
                            else "corrected"
                            if record["projection"] == PROJECTION_CORRECTED and info["decision"] == CORRECTED
                            else "given"
                        ),
                        **({"given_pose_offset_p90_m": offsets[cam]} if cam in offsets else {}),
                        # Shown only when another lighting's reference decided some windows (night games).
                        **(
                            {"windows_by_reference": info["windows_by_reference"]}
                            if any(
                                n for name, n in (info.get("windows_by_reference") or {}).items() if name != "primary"
                            )
                            else {}
                        ),
                    }
                    for cam, info in gate["cameras"].items()
                },
            }
        )
        if reaimed:
            record["given_calibration_reaimed"] = reaimed
    except Exception as exc:  # a trust check fails closed; it never stops the run
        projected = None
        record.update(
            {
                "status": FAILED,
                "projection": PROJECTION_GIVEN,
                "reasons": [f"pose check error: {type(exc).__name__}: {exc}"],
            }
        )
        record.pop("projection_calibration_sha256", None)
        record.pop("pose_schedule", None)
    else:
        if out_dir is not None:
            try:
                # The game calibration this run's own pose calls for, written whether or not it was applied.
                text = game_calibration_text or _game_calibration_text(gate, policy)
                record["outputs"] = _write_outputs(gate, text, videos, Path(out_dir), schedules)
            except Exception as exc:  # the verdict stands; only its files are missing
                record["outputs_error"] = f"{type(exc).__name__}: {exc}"
    record["elapsed_s"] = round(time.time() - started, 1)
    if projected is not None:
        return projected, record
    return apply_pose_check(points_payload, record), record
