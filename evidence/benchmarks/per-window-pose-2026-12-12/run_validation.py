"""Per-window pose validation (2026-12-12): does a pose per window follow a creeping camera better than one pose?

  A cones       10 Oct 2026 practice (Marking-3 cones still on the pitch, both cameras creep). Each cone is
                found by template matching in the median background at every window's sample time and half-way
                between windows (times the gate never measured), then projected three ways: with the calibration
                as given (no pose check), with one pose for the game (corrected_pose_inheritance) and per window
                (per_window_pose_inheritance). Error = distance from where the same calibration puts that cone in
                the reference frame, so calibration error cancels and only pose tracking is measured. Cone
                tracking is independent of the gate's SIFT registration. Players kick cones and collect them at
                the end, so at each time only cones that agree with the cones' own consensus camera motion
                (RANSAC homography over all tracked cones, 1.5 px) count, the same cones for every method; a time
                with fewer than MIN_STATIC such cones is left out.
  B leave-one   For every interior window of the 10 Oct practice and QF-2 (whose right-camera file creeps 0.57
                -> 0.1 m and fails one pose per game), the pose predicted from its two neighbours alone vs the
                pose the gate measured there (p90 metres at the reference support points).
  C qf2_runs    The three whole-match QF-2 reruns (from the finish bundle): PR #74 code, this branch with
                per-window pose off, and on (made by qf2_runs.sh; this script only compares them).

Usage (from the repo root, the .vision venv):
  DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=product_pipeline/src \\
    python evidence/benchmarks/per-window-pose-2026-12-12/run_validation.py [cones] [leave_one] [qf2_runs]
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.calibrate_field import solve_field_calibration_payload
from product_pipeline.calibration_pose_check import _pose_schedules
from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.pose_schedule import PoseSchedule
from product_pipeline.research.calibration_pose_recovery import undistort_image

from product_pipeline import calibration_drift_gate as gate

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = Path("/Users/adityanair/Dev/skillytics/output/per_window_pose_2026_12_12")
FIELD = FieldSpec(length_m=37.25, width_m=27.75)
PROKICK = REPO / "product_pipeline/calibration/grounds/prokick.yaml"
QF_ERA = REPO / "product_pipeline/calibration/grounds/prokick_qf_era.yaml"
OCT10 = {cam: Path.home() / f"Desktop/Latest-practice/{cam}_2026-06-27_20-39-12.mp4" for cam in ("cam0", "cam1")}
WINDOW_S = 120.0
TEMPLATE_HALF = 10  # 21 x 21 px around each cone in the reference frame
SEARCH_HALF = 22  # cones are looked for within +-12 px of where they were (the creep is 1-3 px)
MIN_SCORE = 0.5  # a cone matched worse than this (covered, in a moving shadow edge) is not tracked at that time
STATIC_PX = 1.5  # cones off the cones' own consensus motion by more than this have been moved
MIN_STATIC = 8
METHODS = ("given", "one_pose", "per_window")


def _p90(values) -> float:
    return round(float(np.percentile(np.asarray(values), 90)), 4)


def _track(reference_und: np.ndarray, target_und: np.ndarray, points: np.ndarray):
    """Each cone's position in the target (sub-pixel template match) and its match score."""
    ref_gray = cv2.cvtColor(reference_und, cv2.COLOR_BGR2GRAY)
    tgt_gray = cv2.cvtColor(target_und, cv2.COLOR_BGR2GRAY)
    found, scores = [], []
    for x, y in points:
        cx, cy = int(round(x)), int(round(y))
        template = ref_gray[cy - TEMPLATE_HALF : cy + TEMPLATE_HALF + 1, cx - TEMPLATE_HALF : cx + TEMPLATE_HALF + 1]
        area = tgt_gray[cy - SEARCH_HALF : cy + SEARCH_HALF + 1, cx - SEARCH_HALF : cx + SEARCH_HALF + 1]
        if template.shape != (2 * TEMPLATE_HALF + 1,) * 2 or area.shape != (2 * SEARCH_HALF + 1,) * 2:
            found.append((np.nan, np.nan))
            scores.append(-1.0)
            continue
        result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (bx, by) = cv2.minMaxLoc(result)
        dx = dy = 0.0
        if 0 < bx < result.shape[1] - 1:
            left, mid, right = result[by, bx - 1], result[by, bx], result[by, bx + 1]
            dx = 0.5 * (left - right) / (left - 2 * mid + right + 1e-12)
        if 0 < by < result.shape[0] - 1:
            up, mid, down = result[by - 1, bx], result[by, bx], result[by + 1, bx]
            dy = 0.5 * (up - down) / (up - 2 * mid + down + 1e-12)
        # The best match's centre, relative to where the template was cut: the cone's shift since the reference.
        offset = SEARCH_HALF - TEMPLATE_HALF
        found.append((x + bx + dx - offset, y + by + dy - offset))
        scores.append(float(score))
    return np.asarray(found, dtype=np.float64), np.asarray(scores)


def cones() -> dict:
    ground = gate.load_ground(PROKICK)
    report = gate.run_gate(PROKICK, OCT10, window_s=WINDOW_S)
    eligibility = {
        policy: {
            cam: gate.inheritance_eligibility(info, report["thresholds"], policy)
            for cam, info in report["cameras"].items()
        }
        for policy in gate.POLICIES
    }
    game = gate.game_calibration(report, gate.SCHEDULE_POLICY)
    schedules = _pose_schedules(report, [c for c, i in report["cameras"].items() if i["decision"] == gate.CORRECTED])
    given = solve_field_calibration_payload(copy.deepcopy(ground["calibration"]), FIELD)
    one_pose = solve_field_calibration_payload(game, FIELD)
    out = {"gate": {}, "cameras": {}}
    series = {}
    for cam, block in gate.CAMERAS.items():
        camera = ground["cameras"][cam]
        info = report["cameras"][cam]
        out["gate"][cam] = {
            "decision": info["decision"],
            "windows": len(info["windows"]),
            "within_game_spread_p90_m": info.get("within_game_spread_p90_m"),
            "max_window_step_p90_m": info.get("max_window_step_p90_m"),
            "max_covered_area_shift_p90_m": info.get("max_covered_area_shift_p90_m"),
            "one_pose_policy_eligible": eligibility[gate.INHERITANCE_POLICY][cam]["eligible"],
            "per_window_policy_eligible": eligibility[gate.SCHEDULE_POLICY][cam]["eligible"],
        }
        H_given = np.asarray(given[block]["homography_img_to_field"])
        H_one = np.asarray(one_pose[block]["homography_img_to_field"])
        schedule = PoseSchedule(schedules[cam], H_one) if cam in schedules else None
        reference_und = undistort_image(cv2.imread(str(camera["reference_frame"])), camera["intrinsics"])
        points = np.asarray(camera["support_ref"], dtype=np.float64)
        truth = gate._map(points, H_given)
        _, duration = gate.video_timing(OCT10[cam])
        samples = []
        for start, background in gate.window_backgrounds(OCT10[cam], WINDOW_S / 2):
            found, scores = _track(reference_und, undistort_image(background, camera["intrinsics"]), points)
            samples.append(
                {
                    "time_s": gate.pose_time_s(start, duration),
                    "kind": "window" if start % WINDOW_S == 0 else "between",
                    "found": found,
                    "scores": scores,
                }
            )
        rows = []
        for s in samples:
            tracked = (s["scores"] >= MIN_SCORE) & np.isfinite(s["found"]).all(axis=1)
            if tracked.sum() < MIN_STATIC:
                continue
            _, inliers = cv2.findHomography(points[tracked], s["found"][tracked], cv2.RANSAC, STATIC_PX)
            keep = np.zeros(len(points), dtype=bool)
            keep[np.flatnonzero(tracked)[inliers.ravel().astype(bool)]] = True
            if keep.sum() < MIN_STATIC:
                continue
            homographies = {
                "given": H_given,
                "one_pose": H_one,
                "per_window": schedule.homography_at_time(s["time_s"]) if schedule else H_given,
            }
            errors = {
                m: np.linalg.norm(gate._map(s["found"][keep], H) - truth[keep], axis=1) for m, H in homographies.items()
            }
            rows.append(
                {
                    "time_min": round(s["time_s"] / 60, 2),
                    "kind": s["kind"],
                    "cones": int(keep.sum()),
                    "cone_creep_px_median": round(
                        float(np.median(np.linalg.norm(s["found"][keep] - points[keep], axis=1))), 3
                    ),
                    **{f"{m}_p90_m": _p90(e) for m, e in errors.items()},
                }
            )
        series[cam] = rows
        summary = {
            "cones_total": int(len(points)),
            "times_used": len(rows),
            "times_left_out": len(samples) - len(rows),
            "cones_per_time_median": int(np.median([r["cones"] for r in rows])),
        }
        for kind in ("window", "between"):
            chosen = [r for r in rows if r["kind"] == kind]
            summary[kind] = {
                "samples": len(chosen),
                **{f"{m}_worst_p90_m": max(r[f"{m}_p90_m"] for r in chosen) for m in METHODS},
                **{f"{m}_median_p90_m": round(float(np.median([r[f"{m}_p90_m"] for r in chosen])), 4) for m in METHODS},
            }
        out["cameras"][cam] = {**summary, "samples": rows}
    _plot(series, HERE / "cones_oct10_error_over_time.png")
    return out


def _plot(series: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"given": "#9aa0a6", "one_pose": "#d9822b", "per_window": "#2b7bd9"}
    labels = {"given": "calibration as given", "one_pose": "one pose per game", "per_window": "pose per window"}
    fig, axes = plt.subplots(1, len(series), figsize=(12, 4.2), sharey=True)
    for ax, (cam, rows) in zip(np.atleast_1d(axes), series.items()):
        for method in METHODS:
            for kind, marker in (("window", "o"), ("between", "x")):
                chosen = [r for r in rows if r["kind"] == kind]
                ax.plot(
                    [r["time_min"] for r in chosen],
                    [r[f"{method}_p90_m"] for r in chosen],
                    marker,
                    color=colours[method],
                    label=f"{labels[method]} ({'window' if kind == 'window' else 'between windows'})",
                    markersize=5,
                )
            ax.plot(
                [r["time_min"] for r in rows], [r[f"{method}_p90_m"] for r in rows], "-", color=colours[method], lw=1
            )
        ax.axhline(0.25, color="#c0392b", lw=0.8, ls="--")
        ax.set_title(f"10 Oct practice, {cam}: static cones, p90 position error")
        ax.set_xlabel("minutes into the practice")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("metres (p90 over the cones)")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def _leave_one_out(report: dict, ground_path: Path) -> dict:
    ground = gate.load_ground(ground_path)
    out = {}
    for cam, info in report["cameras"].items():
        windows = info["windows"]
        if any("reference_to_target" not in w for w in windows):
            out[cam] = {"skipped": "a window has no pose"}
            continue
        camera = ground["cameras"][cam]
        P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
        fields = gate._pose_fields(windows, camera)
        times = [w.get("pose_time_s", w["window_start_s"] + gate.SAMPLE_SPAN_S / 2) for w in windows]
        errors, one_pose = [], []
        medoid, _ = gate._medoid_window(windows, camera)
        for i in range(1, len(windows) - 1):
            # The schedule without window i: its pose interpolated from the windows either side.
            neighbours = {
                "fps": 30.0,
                "P": P.tolist(),
                "base_reference_to_target": windows[i - 1]["reference_to_target"],
                "windows": [
                    {"pose_time_s": times[j], "reference_to_target": windows[j]["reference_to_target"]}
                    for j in (i - 1, i + 1)
                ],
            }
            R = PoseSchedule(neighbours, np.eye(3)).rotation_at(times[i])
            M = gate.rotation_homography(R, P)
            predicted_field = gate._map(gate._map(camera["support_ref"], M), camera["H_ref"])
            errors.append(gate._pose_distance_p90(predicted_field, fields[i]))
            one_pose.append(gate._pose_distance_p90(fields[medoid], fields[i]))
        out[cam] = {
            "decision": info["decision"],
            "interior_windows": len(errors),
            "per_window_predicted_p90_m": {"median": round(float(np.median(errors)), 4), "max": round(max(errors), 4)},
            "one_pose_p90_m": {"median": round(float(np.median(one_pose)), 4), "max": round(max(one_pose), 4)},
            "max_window_step_p90_m": info.get("max_window_step_p90_m"),
        }
    return out


def leave_one() -> dict:
    out = {}
    oct10 = OUTPUT / "gate_oct10.json"
    if not oct10.exists():
        report = gate.run_gate(PROKICK, OCT10, window_s=WINDOW_S)
        oct10.write_text(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, indent=1))
    out["oct10_practice"] = _leave_one_out(json.loads(oct10.read_text()), PROKICK)
    qf2 = OUTPUT / "qf2_on/pose_check/pose_check_report.json"
    if qf2.exists():
        out["qf2"] = _leave_one_out(json.loads(qf2.read_text()), QF_ERA)
    return out


def qf2_runs() -> dict:
    out = {}
    for name in ("qf2_base", "qf2_off", "qf2_on"):
        manifest = json.loads((OUTPUT / name / "run_manifest.json").read_text())
        quality = manifest["distance_quality"]
        record = quality["calibration_pose_check"]
        out[name] = {
            "pose_check": record["status"],
            "reasons": record.get("reasons"),
            "per_window_pose": record.get("per_window_pose"),
            "per_camera": {
                cam: {
                    k: v
                    for k, v in info.items()
                    if k
                    in (
                        "decision",
                        "projected_pose",
                        "within_game_spread_p90_m",
                        "max_window_step_p90_m",
                        "corrected_pose_would_inherit",
                    )
                }
                for cam, info in (record.get("per_camera") or {}).items()
            },
            "accuracy_validation": quality["calibration_accuracy_validation"]["status"],
        }
    out["differences"] = _compare_runs()
    return out


def _positions(run: str, side: str) -> dict:
    """Every projected player point of one camera, keyed by frame and its place in the frame's track list."""
    data = json.loads((OUTPUT / run / f"detections_{side}_tracks.json").read_text())
    return {
        (f["frame_index"], i): t["field_xy_m"]
        for f in data["frames"]
        for i, t in enumerate(f.get("tracks", []))
        if t.get("field_xy_m") is not None
    }


OUTPUT_FILES = (
    "detections_left_tracks.json",
    "detections_right_tracks.json",
    "ball_tracks_left.json",
    "ball_tracks_right.json",
    "ball_timeline.json",
    "field_positions_timeline.json",
    "player_metrics.json",
    "game_analytics.json",
    "post_game_report.json",
)


def _compare_runs() -> dict:
    import hashlib

    def digest(run: str, name: str) -> str:
        return hashlib.sha256((OUTPUT / run / name).read_bytes()).hexdigest()

    out = {
        "identical_files": {
            name: {
                "base_vs_off": digest("qf2_base", name) == digest("qf2_off", name),
                "off_vs_on": digest("qf2_off", name) == digest("qf2_on", name),
            }
            for name in OUTPUT_FILES
        },
        "metric_eligibility": {
            run: {
                metric: info["status"]
                for metric, info in json.loads((OUTPUT / run / "post_game_report.json").read_text())[
                    "metric_eligibility"
                ].items()
            }
            for run in ("qf2_off", "qf2_on")
        },
    }
    for side in ("left", "right"):
        base, off, on = (_positions(run, side) for run in ("qf2_base", "qf2_off", "qf2_on"))
        same_keys = base.keys() == off.keys() == on.keys()
        moved = np.asarray([np.hypot(*np.subtract(on[k], off[k])) for k in off]) if same_keys else np.asarray([])
        out[side] = {
            "points": len(off),
            "same_track_points": same_keys,
            "base_equals_off": base == off,
            "on_minus_off_m": {
                "median": round(float(np.median(moved)), 4),
                "p90": _p90(moved),
                "max": round(float(moved.max()), 4),
            }
            if moved.size
            else None,
        }
    return out


def main(argv: list[str]) -> int:
    parts = argv or ["cones", "leave_one", "qf2_runs"]
    summary_path = HERE / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for part in parts:
        summary[part] = {"cones": cones, "leave_one": leave_one, "qf2_runs": qf2_runs}[part]()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({part: summary[part]}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
