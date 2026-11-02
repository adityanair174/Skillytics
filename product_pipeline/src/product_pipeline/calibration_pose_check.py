"""Per-run pose check: a calibration's held-out evidence counts for a match only in the pose it was measured in.

Held-out evidence describes a calibration at one camera pose: the ground's reference
(``calibration/grounds/*.yaml``: reference calibration + empty-pitch reference frames). Cameras are fixed
per ground but the mount creeps, so before a run reports ``held_out_validated`` it checks its own two
videos against that reference with the drift gate (``calibration_drift_gate``, ADR-0008):

* The run's ground is the registry entry whose reference calibration this is: the same content, apart
  from a ``pose_check`` block, so the gate's own ``game_calibration.yaml`` for an unchanged game binds
  too. Cloud jobs get a byte copy of the tracked file (``ground_ingest publish-ground``), so they bind.
* The held-out evidence counts only when every camera is ``unchanged`` (covered-area shift p90 <= 0.25 m).
  The run keeps projecting with the calibration it was given, so a ``corrected`` camera does not count
  either, even when its corrected pose would inherit under ``corrected_pose_inheritance/1.0.0``: this run
  does not use that pose. The gate's ``game_calibration.yaml`` is written for a run that would.
* Anything else fails closed: no ground entry, two entries, a gate error. The held-out block is replaced
  by ``status: unavailable`` with the reason, so metres-based metrics stay withheld.

Calibrations that claim no held-out evidence are not checked: there is nothing to keep or withdraw.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from .calibration_evidence import EVIDENCE_KEY, HELD_OUT_AVAILABLE, HELD_OUT_UNAVAILABLE, resolve_repo_path

POSE_CHECK_VERSION = "run_pose_check/1.0.0"
REGISTRY = "product_pipeline/calibration/grounds"
NOT_REQUIRED = "not_required"
PASSED = "passed"
FAILED = "failed"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _calibration_content(path: Path) -> Dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {key: value for key, value in payload.items() if key != "pose_check"}


def find_grounds(calibration_path: Path, registry_dir: Optional[Path] = None) -> List[Path]:
    """Registry entries whose reference calibration this is (same content; a gate's pose_check block aside)."""
    registry = Path(registry_dir) if registry_dir is not None else resolve_repo_path(REGISTRY)
    target = _calibration_content(calibration_path)
    matches = []
    for entry_path in sorted(registry.glob("*.yaml")):
        entry = yaml.safe_load(entry_path.read_text(encoding="utf-8")) or {}
        reference = entry.get("reference_calibration")
        if not reference or not entry.get("reference_frames"):
            continue  # no reference frames, no pose to check against
        reference_path = resolve_repo_path(str(reference))
        if reference_path.is_file() and _calibration_content(reference_path) == target:
            matches.append(entry_path)
    return matches


def _claims_held_out(points_payload: Mapping[str, Any]) -> bool:
    evidence = points_payload.get(EVIDENCE_KEY)
    held_out = evidence.get("held_out_validation") if isinstance(evidence, Mapping) else None
    return isinstance(held_out, Mapping) and str(held_out.get("status", "")).strip() == HELD_OUT_AVAILABLE


def apply_pose_check(
    points_payload: Mapping[str, Any], record: Optional[Mapping[str, Any]], calibration_sha256: Optional[str] = None
) -> Dict[str, Any]:
    """The calibration payload with its held-out evidence kept only if ``record`` passed for this file.

    Also used by reruns, which re-solve a calibration from a run's manifest: a record for another file
    (``calibration_sha256`` differs) or no record at all withdraws the evidence.
    """
    payload = copy.deepcopy(dict(points_payload))
    if not _claims_held_out(payload):
        return payload
    if record is None:
        reason = "no pose check was recorded for this run"
    elif calibration_sha256 is not None and record.get("calibration_sha256") != calibration_sha256:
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
    from .calibration_drift_gate import CORRECTED, UNCHANGED

    reasons = []
    for cam, info in gate["cameras"].items():
        decision = info.get("decision")
        if decision == UNCHANGED:
            continue
        if decision == CORRECTED:
            note = (
                "its corrected pose would inherit, but this run projects with the reference pose"
                if eligibility[cam]["eligible"]
                else ", ".join(eligibility[cam]["reasons"])
            )
            reasons.append(
                f"{cam} moved (covered-area shift p90 up to {info.get('max_covered_area_shift_p90_m')} m; {note})"
            )
        else:
            reasons.append(f"{cam} pose not verified (registration too weak in at least one window)")
    return reasons


def _write_outputs(gate: Mapping[str, Any], videos: Mapping[str, Path], out_dir: Path) -> Dict[str, str]:
    from .calibration_drift_gate import draw_overlay, game_calibration, window_backgrounds

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {k: v for k, v in gate.items() if not k.startswith("_")}
    paths = {
        "report": out_dir / "pose_check_report.json",
        "game_calibration": out_dir / "game_calibration.yaml",
    }
    paths["report"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    paths["game_calibration"].write_text(yaml.safe_dump(game_calibration(gate), sort_keys=False, width=120))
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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Check this run's cameras against its calibration's ground; return (payload to solve, record).

    ``videos`` maps the ground's cameras to this run's files: ``{"cam0": left_video, "cam1": right_video}``.
    The record goes into the run manifest (``distance_quality.calibration_pose_check``).
    """
    started = time.time()
    record: Dict[str, Any] = {"version": POSE_CHECK_VERSION, "calibration_sha256": file_sha256(calibration_path)}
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

    try:
        from .calibration_drift_gate import UNCHANGED, inheritance_eligibility, run_gate

        gate = run_gate(grounds[0], videos, window_s=window_s)
        eligibility = {cam: inheritance_eligibility(info, gate["thresholds"]) for cam, info in gate["cameras"].items()}
        reasons = _camera_reasons(gate, eligibility)
        passed = set(gate["cameras"]) == set(videos) and all(
            info["decision"] == UNCHANGED for info in gate["cameras"].values()
        )
        record.update(
            {
                "status": PASSED if passed else FAILED,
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
                        "corrected_pose_would_inherit": eligibility[cam]["eligible"],
                    }
                    for cam, info in gate["cameras"].items()
                },
            }
        )
    except Exception as exc:  # a trust check fails closed; it never stops the run
        record.update({"status": FAILED, "reasons": [f"pose check error: {type(exc).__name__}: {exc}"]})
    else:
        if out_dir is not None:
            try:
                record["outputs"] = _write_outputs(gate, videos, Path(out_dir))
            except Exception as exc:  # the verdict stands; only its pictures are missing
                record["outputs_error"] = f"{type(exc).__name__}: {exc}"
    record["elapsed_s"] = round(time.time() - started, 1)
    return apply_pose_check(points_payload, record), record
