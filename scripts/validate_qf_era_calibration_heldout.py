#!/usr/bin/env python3
"""Held-out validation for the QF-era Pro Kick calibration (2025-07-05: Game 2, QF-1, QF-2).

calibration_qf_era_camera_model.yaml fits each camera to every QF-1 click, so it cannot carry held-out
evidence. This script solves the same lens-fixed camera model (scripts/solve_qf_era_calibration.py) on a
training subset and measures the full points it never saw, which is what the evidence contract asks for:
at least 4 points per camera withheld from the one solve that ships (calibration_evidence.py).

Which points can be withheld. Each camera has 5 usable full points: 3-4 on its own goal line (corners and
goal-post bases), plus halfway x far touchline. The line clicks run along three lines only (far touchline,
near touchline, halfway), none along a goal line. A k=4 fold therefore keeps one full point, and it is only
solvable when that point pins the goal line from off those three lines: the fold tables in the report show
that keeping the camera's own far corner or the halfway point on the far touchline leaves camera height and
tilt free (the fit is off by metres, and cam0 puts the camera below the ground). The shipped fold keeps each camera's goal-post base nearer the cameras
(W = 15.625 m) and withholds the other four; the report lists every fold, including the far-post one.

Fits start from another visit's camera pose (Marking-3, cross-checked from January), never from the full
QF-1 fit, so the withheld points cannot leak in through the starting values.

Also written: an empty-pitch reference frame per camera (median of QF-1 frames around 3600, the click frame)
and the ground entry grounds/prokick_qf_era.yaml, so calibration_drift_gate can check QF-1 and QF-2 against
this pose and let them inherit the validation (corrected_pose_inheritance/1.0.0).

The human decision is part of the evidence: without --decision pass the block is written as pending_review
and the contract rejects it, so metres-based metrics stay withheld.

Usage (from the repo root):
  PYTHONPATH=product_pipeline/src .vision/bin/python scripts/validate_qf_era_calibration_heldout.py \
    [--qf1-dir "$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"] \
    [--decision pass --decided-by NAME]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np
import yaml
from product_pipeline.calibration_evidence import (
    build_evidence_payload,
    build_in_sample_fit,
    evaluate_held_out_validation,
    summarize_point_residuals,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solve_qf_era_calibration as qf  # noqa: E402

CAL = qf.CAL
REPO = qf.REPO
# The full point each camera keeps in the shipped fold: the goal-post base at its own goal nearer the cameras.
KEEP = {"cam0": (37.25, 15.625), "cam1": (0.0, 15.625)}
START = "marking3_2026_10_10"
CROSS_CHECK_START = "january_marker_2026_01_12"


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO))


def fold_table(clicks: Sequence[Dict[str, Any]], P: np.ndarray, start: np.ndarray) -> List[Dict[str, Any]]:
    """Every k=4 fold: keep one full point plus all line clicks, score the other four."""
    full = [c for c in clicks if c["kind"] == "full"]
    lines = [c for c in clicks if c["kind"] != "full"]
    rows = []
    for keep in range(len(full)):
        pose = qf.fit_camera(lines + [full[keep]], P, start)
        G = qf.camera_homography(P, pose)
        errors = [qf.field_error_m(G, c) for i, c in enumerate(full) if i != keep]
        rows.append(
            {
                "kept": [full[keep]["L"], full[keep]["W"]],
                "held_out_mean_m": round(float(np.mean(errors)), 4),
                "held_out_max_m": round(float(np.max(errors)), 4),
                "camera": qf.describe_camera(pose),
            }
        )
    return rows


def shift_vs(G_a: np.ndarray, G_b: np.ndarray, image_points: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Metres between where two calibrations put the same undistorted pixels."""
    uv = np.c_[np.asarray(image_points, float), np.ones(len(image_points))]
    a = uv @ np.linalg.inv(G_a).T
    b = uv @ np.linalg.inv(G_b).T
    d = np.linalg.norm(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:], axis=1)
    return {"median_m": round(float(np.median(d)), 4), "p90_m": round(float(np.percentile(d, 90)), 4)}


def solve_heldout(f: str, clicks: List[Dict[str, Any]], lens: Dict[str, Any]) -> Dict[str, Any]:
    P = np.asarray(lens["newK_P"], float)
    used = [c for c in clicks if not c["edge"]]
    starts = {n: qf.reference_camera(p, qf.TODAYS_LENS[f], P)["pose"] for n, p in qf.REFERENCE_CALIBRATIONS.items()}
    held = [c for c in used if c["kind"] == "full" and (c["L"], c["W"]) != KEEP[f]]
    train = [c for c in used if c not in held]
    if len(held) != 4:
        raise RuntimeError(f"{f}: expected to withhold 4 full points, got {len(held)}")
    pose = qf.fit_camera(train, P, starts[START])
    cross = qf.fit_camera(train, P, starts[CROSS_CHECK_START])
    if not np.allclose(pose, cross, atol=1e-3):
        raise RuntimeError(f"{f}: the held-out fit depends on its starting pose")
    G = qf.camera_homography(P, pose)
    G_full = qf.camera_homography(P, qf.fit_camera(used, P, starts[START]))
    return {
        "file": f,
        "slot": qf.SLOT[f],
        "view": qf.VIEW[f],
        "kept_full_point": list(KEEP[f]),
        "training": {"full_points": 1, "line_clicks": sum(c["kind"] != "full" for c in train)},
        "held_out_points": [
            {"L": c["L"], "W": c["W"], "raw_px": c["raw"], "error_m": round(qf.field_error_m(G, c), 4)} for c in held
        ],
        "camera": qf.describe_camera(pose),
        "same_fit_from_january_start": True,
        "in_sample": {
            "point_residuals_m": [qf.field_error_m(G, c) for c in train if c["kind"] == "full"],
            "line_deviations_m": [qf.field_error_m(G, c) for c in train if c["kind"] != "full"],
        },
        "shift_vs_full_fit_at_clicks": shift_vs(G, G_full, [c["und"] for c in used]),
        "folds_k4": fold_table(used, P, starts[START]),
        "_G": G,
        "_held": held,
        "_train": train,
    }


def render_heldout(f: str, frame: np.ndarray, solved: Dict[str, Any], lens, clicks, out: Path) -> Path:
    image = frame.copy()
    qf._draw_pitch(image, solved["_G"], lens, (230, 230, 230), 1, grid=True)
    qf._draw_pitch(image, solved["_G"], lens, (60, 255, 60), 3, grid=False)
    for c in solved["_train"]:
        u, v = (int(round(x)) for x in c["raw"])
        if c["kind"] == "full":
            cv2.circle(image, (u, v), 11, (255, 255, 0), 3, cv2.LINE_AA)
        else:
            cv2.circle(image, (u, v), 4, (0, 255, 255), -1, cv2.LINE_AA)
    for c in clicks:
        if c["edge"]:
            cv2.circle(image, tuple(int(round(x)) for x in c["raw"]), 9, (0, 0, 255), 2, cv2.LINE_AA)
    for c in solved["_held"]:
        u, v = (int(round(x)) for x in c["raw"])
        raw, ok = qf._field_to_raw(solved["_G"], lens, np.asarray([[c["L"], c["W"]]]))
        if ok[0]:
            cv2.drawMarker(image, tuple(int(round(x)) for x in raw[0]), (255, 0, 255), cv2.MARKER_CROSS, 26, 2)
        cv2.circle(image, (u, v), 13, (255, 0, 255), 2, cv2.LINE_AA)
        text = f"{qf.field_error_m(solved['_G'], c):.2f} m"
        for colour, thick in (((0, 0, 0), 4), ((255, 0, 255), 2)):
            cv2.putText(image, text, (u + 14, v - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, thick, cv2.LINE_AA)
    errors = [p["error_m"] for p in solved["held_out_points"]]
    bar = np.zeros((86, image.shape[1], 3), np.uint8)
    line1 = (
        f"QF-1 (2025-07-05) file {f} = {solved['view']} | HELD-OUT check: fit on {solved['training']['line_clicks']} "
        f"line clicks + 1 goal-post base (cyan), 4 full points withheld (magenta): mean {np.mean(errors):.2f} m, "
        f"max {np.max(errors):.2f} m"
    )
    line2 = (
        "green: pitch from the held-out fit, white: 5 m grid | magenta circle: where the point was clicked, "
        "cross: where the fit puts it, label: error in metres | yellow: line clicks | red: dropped, frame edge"
    )
    cv2.putText(bar, line1, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, line2, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    path = out / f"qf1_{f}_heldout.jpg"
    cv2.imwrite(str(path), np.vstack([bar, image]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clicks", type=Path, default=CAL / "qf1_clicks.json")
    ap.add_argument(
        "--camera-intrinsics", type=Path, default=CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json"
    )
    ap.add_argument("--qf-era-intrinsics", type=Path, default=CAL / "camera_intrinsics_qf_era.json")
    ap.add_argument("--qf1-dir", type=Path, default=qf.DEFAULT_QF1_DIR, help="Folder with the QF-1 videos.")
    ap.add_argument("--output-yaml", type=Path, default=CAL / "calibration_qf_era_heldout.yaml")
    ap.add_argument("--evidence-dir", type=Path, default=CAL / "evidence" / "qf_era_heldout")
    ap.add_argument("--ground", type=Path, default=CAL / "grounds" / "prokick_qf_era.yaml")
    ap.add_argument("--reference-frames-dir", type=Path, default=CAL / "reference_frames")
    ap.add_argument("--decision", default="pending_review", help="'pass' once a person has reviewed the evidence.")
    ap.add_argument("--decided-by", default=None)
    args = ap.parse_args(argv)
    if args.decision == "pass" and not args.decided_by:
        ap.error("--decision pass needs --decided-by")

    lenses = qf.load_lenses(args.camera_intrinsics)
    clicks = qf.load_clicks(args.clicks, lenses)
    solved = {f: solve_heldout(f, clicks[f], lenses[f]) for f in qf.FILES}

    videos = {f: args.qf1_dir / f"{f}_{qf.QF1_STEM}.mp4" for f in qf.FILES}
    missing = [str(v) for v in videos.values() if not v.exists()]
    if missing:
        raise SystemExit(f"QF-1 videos not found: {missing} (needed for the evidence images and reference frames)")
    frames = {f: qf.median_background(v) for f, v in videos.items()}
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [render_heldout(f, frames[f], solved[f], lenses[f], clicks[f], args.evidence_dir) for f in qf.FILES]
    references = {}
    for f in qf.FILES:
        references[f] = args.reference_frames_dir / f"prokick_qf_era_{f}_reference.png"
        cv2.imwrite(str(references[f]), frames[f])

    per_camera = {}
    for f in qf.FILES:
        per_camera[qf.SLOT[f]] = {
            **summarize_point_residuals(p["error_m"] for p in solved[f]["held_out_points"]),
            "source": _rel(args.clicks),
            "note": (
                f"QF-1 frame {qf.QF1_FRAME} clicks, file {f} ({solved[f]['view']}): the full points other than the "
                f"kept goal-post base {solved[f]['kept_full_point']}, removed from the fit entirely."
            ),
        }
    held_out = {
        "status": "available",
        "independent_of_solve": True,
        "decision": args.decision,
        "method": (
            "Lens-fixed camera model (6 parameters per camera, scripts/solve_qf_era_calibration.py) fitted to the "
            "QF-1 line clicks (far touchline, near touchline, halfway) plus one full point, the goal-post base at "
            "the camera's own goal nearer the cameras (W = 15.625 m). The other four full points per camera "
            "(goal-line corner(s), far post, halfway x far touchline) are withheld and measured through the fit. "
            "Fits start from the Marking-3 camera pose and give the same answer from the January one, so no "
            "withheld point enters through the starting values."
        ),
        "limitations": (
            "One frame of one session (QF-1, 2025-07-05): this measures interpolation within the pose, not drift "
            "across days; QF-1 and QF-2 reach it through calibration_drift_gate (ground prokick_qf_era). Only one "
            "full point stays in each fit, and the fold is solvable only because that point pins the goal line: of "
            "the five k=4 folds per camera, the two that keep the camera's own far corner or the halfway point on "
            "the far touchline are not identifiable (camera height and tilt run free; folds_k4 in the report). The kept point was chosen after the fold table was "
            "seen; the far-post alternative also passes (supplementary). Withheld points sit on the goal line and "
            "the far touchline; only cam0 has a near-touchline one (its corner), cam1's near corner is at the frame "
            "edge and was not used, so the near band of the left half is checked by line clicks only."
        ),
        "evidence_artifacts": [_rel(p) for p in artifacts],
        "per_camera": per_camera,
        "supplementary": {
            "folds_k4": {qf.SLOT[f]: solved[f]["folds_k4"] for f in qf.FILES},
            "shift_vs_all_clicks_fit_at_clicks_m": {
                qf.SLOT[f]: solved[f]["shift_vs_full_fit_at_clicks"] for f in qf.FILES
            },
            "all_clicks_fit_leave_one_out": "evidence/qf_era_camera_model/solve_report.json (cross-validation)",
        },
    }
    if args.decided_by:
        held_out["decided_by"] = args.decided_by

    payload: Dict[str, Any] = yaml.safe_load((CAL / "calibration_qf_era_camera_model.yaml").read_text())
    payload = {k: v for k, v in payload.items() if k not in ("left_camera", "right_camera", "calibration_evidence")}
    payload["source_note"] = (
        "Pro Kick, camera pose of the 2025-07-05 afternoon (Game 2, QF-1, QF-2 share it). Lens-fixed camera model "
        "per camera fitted to the QF-1 line clicks plus one goal-post base, with four full points per camera held "
        "out (frame 3600). Keeps the QF-era file labels: left_camera = file cam0 (sees the right half), "
        "right_camera = file cam1; pair ONLY with camera_intrinsics_qf_era.json. Generated by "
        "scripts/validate_qf_era_calibration_heldout.py."
    )
    for f in qf.FILES:
        # Support (where projection counts as exact) stays the hull of every click, held-out ones included:
        # it describes where the pose was measured, and keeps runs comparable with the all-clicks file.
        payload[qf.SLOT[f]] = qf.bridge_block(solved[f]["_G"], lenses[f], clicks[f])
    payload["calibration_evidence"] = build_evidence_payload(
        correspondence_provenance="synthetic_bridge",
        bridge={
            "generator": "scripts/validate_qf_era_calibration_heldout.py",
            "solver": "lens-fixed camera model (position + direction, 6 parameters) per camera, robust least squares "
            "in fisheye-undistorted pixels, point-to-point and point-to-line; 4 full points per camera withheld",
            "clicks_path": _rel(args.clicks),
            "camera_intrinsics": _rel(args.qf_era_intrinsics),
            "note": "image_points are projections of field_points_m through the fitted camera model; findHomography "
            "recovers it exactly. in_sample_fit holds the residuals of the clicks the fit used.",
        },
        in_sample_fit=build_in_sample_fit(
            {
                qf.SLOT[f]: {
                    "point_residuals_m": solved[f]["in_sample"]["point_residuals_m"],
                    "line_deviations_m": solved[f]["in_sample"]["line_deviations_m"],
                }
                for f in qf.FILES
            }
        ),
        held_out_validation=held_out,
    )
    args.output_yaml.write_text(yaml.safe_dump(payload, sort_keys=False, width=120))
    verdict = evaluate_held_out_validation(held_out, field_diagonal_m=float(np.hypot(37.25, 27.75)), repo_root=REPO)

    ground = {
        "ground": "prokick_qf_era",
        "display_name": "Pro Kick (QF era, 2025-07-05)",
        "field_m": {"length": 37.25, "width": 27.75},
        "reference_recorded_on": "2025-07-05",
        "reference_calibration": _rel(args.output_yaml),
        "reference_frames": {f: _rel(references[f]) for f in qf.FILES},
        "camera_intrinsics": _rel(args.qf_era_intrinsics),
        "notes": (
            "QF-era pose (Game 2, QF-1, QF-2). Reference frames = median of QF-1 frames around 3600, the click "
            "frame. File labels kept (cam0 = right half); lenses swapped in camera_intrinsics_qf_era.json."
        ),
    }
    args.ground.write_text(
        "# Ground registry entry for the QF-era camera pose (2025-07-05 tournament at Pro Kick).\n"
        "# Generated by scripts/validate_qf_era_calibration_heldout.py.\n" + yaml.safe_dump(ground, sort_keys=False)
    )

    def public(entry):
        if isinstance(entry, dict):
            return {k: public(v) for k, v in entry.items() if not k.startswith("_")}
        return entry

    report = {
        "output_yaml": _rel(args.output_yaml),
        "ground": _rel(args.ground),
        "evidence_artifacts": [_rel(p) for p in artifacts],
        "contract_verdict": verdict,
        "per_file": {f: public(solved[f]) for f in qf.FILES},
    }
    (args.evidence_dir / "heldout_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(
        json.dumps(
            {
                "verdict": {k: verdict[k] for k in ("accepted", "rejections")},
                **{
                    f: {
                        "held_out": {k: per_camera[qf.SLOT[f]][k] for k in ("n", "mean_m", "max_m")},
                        "camera": solved[f]["camera"],
                        "shift_vs_all_clicks_fit": solved[f]["shift_vs_full_fit_at_clicks"],
                    }
                    for f in qf.FILES
                },
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
