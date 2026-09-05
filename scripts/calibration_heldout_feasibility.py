"""Measure whether a click-based calibration can support held-out validation.

Why this exists
---------------
``calibration_evidence.evaluate_held_out_validation`` can *judge* a held-out
block but nothing in the repo *produces* one, and no calibration currently
carries held-out evidence. That single gap is what keeps
``production_readiness.calibration_validated`` false and withholds every
metre-denominated metric from the post-game report.

Before collecting new field data it is worth knowing what the existing clicks
can and cannot support. This script answers two questions per camera:

1. **Does the calibration generalize?** Leave-one-out: refit without one full
   point, measure that point's 2-D position error. This is an honest
   generalization estimate but cannot be expressed in the evidence contract,
   which requires >= ``HELD_OUT_MIN_OBSERVATIONS_PER_CAMERA`` points withheld
   from a *single* shipped solve.

2. **Can the contract actually be satisfied?** For each k, try every k-subset
   as a simultaneous holdout and report the best achievable mean error. If the
   best k=4 split still fails, the camera does not have enough full points --
   which is a data-collection problem, not an accuracy problem.

Method
------
Mirrors the point+line DLT in ``scripts/solve_qf1_calibration.py`` exactly.
Faithfulness is not assumed: with an empty holdout this reproduces the
published ``calibration_qf1_cam0.json`` homography to ~1e-11 (see
``--verify``).

A full point lying on a field line also constrains that line, so a held-out
point is removed from the point rows *and* the line groups. Removing it from
only one leaks it back into the solve and inflates the result.

Line deviations are deliberately NOT mixed into the point residuals. A line
deviation is a 1-D perpendicular distance -- a point may slide along the line
undetected -- so averaging the two would quietly change what the policy's
``mean_m`` means. That conflation is the exact failure the evidence contract
was introduced to prevent.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, FrozenSet, List, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CAL_DIR = REPO_ROOT / "product_pipeline/calibration"

DEFAULT_CLICKS = CAL_DIR / "qf1_clicks.json"
DEFAULT_INTRINSICS = CAL_DIR / "camera_intrinsics_fisheye_checkerboard_runtime.json"
PUBLISHED_CAM0 = CAL_DIR / "calibration_qf1_cam0.json"

FIELD_L, FIELD_W = 37.25, 27.75
CAMS = {"cam0": "left_camera", "cam1": "right_camera"}

# Normalisation frames, identical to solve_qf1_calibration.py.
T_IMG = np.array([[1 / 960.0, 0, -1.0], [0, 1 / 960.0, -540 / 960.0], [0, 0, 1]])
T_WORLD = np.array([[1 / 20.0, 0, -18.625 / 20.0], [0, 1 / 20.0, -13.875 / 20.0], [0, 0, 1]])
TI_IMG = np.linalg.inv(T_IMG)
TI_WORLD = np.linalg.inv(T_WORLD)

LineKey = Tuple[str, float]
Point = Tuple[float, float]


class Solver:
    def __init__(self, clicks: Sequence[dict], intrinsics: dict) -> None:
        self.clicks = list(clicks)
        self.intrinsics = intrinsics

    def undistort(self, uv: Sequence[Sequence[float]], camkey: str) -> np.ndarray:
        cam = self.intrinsics["cameras"][camkey]
        K = np.array(cam["fisheye_K"])
        D = np.array(cam["fisheye_D"]).reshape(-1, 1)
        P = np.array(cam["newK_P"])
        pts = np.asarray(uv, dtype=float).reshape(-1, 1, 2)
        return cv2.fisheye.undistortPoints(pts, K, D, P=P).reshape(-1, 2)

    @staticmethod
    def _fit_line(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float)
        centroid = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - centroid)
        a, b = vt[-1]
        return np.array([a, b, -(a * centroid[0] + b * centroid[1])])

    @staticmethod
    def _point_rows(xw: float, yw: float, u: float, v: float) -> List[List[float]]:
        world = T_WORLD @ np.array([xw, yw, 1.0])
        world /= world[2]
        img = T_IMG @ np.array([u, v, 1.0])
        img /= img[2]
        xw_, yw_ = world[0], world[1]
        u_, v_ = img[0], img[1]
        return [
            [0, 0, 0, -xw_, -yw_, -1, v_ * xw_, v_ * yw_, v_],
            [xw_, yw_, 1, 0, 0, 0, -u_ * xw_, -u_ * yw_, -u_],
        ]

    @staticmethod
    def _line_rows(world_line: Sequence[float], img_line: Sequence[float]) -> List[List[float]]:
        world = TI_WORLD.T @ np.asarray(world_line, float)
        image = TI_IMG.T @ np.asarray(img_line, float)
        a, b, c = image
        p, q, r = world
        row1 = [0.0] * 9
        row2 = [0.0] * 9
        row1[1] += r * a
        row1[4] += r * b
        row1[7] += r * c
        row1[2] += -q * a
        row1[5] += -q * b
        row1[8] += -q * c
        row2[2] += p * a
        row2[5] += p * b
        row2[8] += p * c
        row2[0] += -r * a
        row2[3] += -r * b
        row2[6] += -r * c
        return [row1, row2]

    def full_points(self, cam: str) -> List[Point]:
        return sorted(
            {
                (float(c["L"]), float(c["W"]))
                for c in self.clicks
                if c["cam"] == cam and c["L"] is not None and c["W"] is not None
            }
        )

    def solve(self, cam: str, holdout: FrozenSet[Point] = frozenset()) -> Tuple[np.ndarray, int, int]:
        """Return (image->field homography, n_full_used, n_lines_used)."""
        rows_for_cam = [c for c in self.clicks if c["cam"] == cam]
        full = [
            (float(c["L"]), float(c["W"]), float(c["u"]), float(c["v"]))
            for c in rows_for_cam
            if c["L"] is not None and c["W"] is not None and (float(c["L"]), float(c["W"])) not in holdout
        ]

        groups: Dict[LineKey, Tuple[List[float], List[Tuple[float, float]]]] = {}
        for c in rows_for_cam:
            L, W = c["L"], c["W"]
            if L is not None and W is not None:
                continue
            if L is not None and W is None:
                groups.setdefault(("L", float(L)), ([1.0, 0.0, -float(L)], []))[1].append((c["u"], c["v"]))
            elif W is not None and L is None:
                groups.setdefault(("W", float(W)), ([0.0, 1.0, -float(W)], []))[1].append((c["u"], c["v"]))

        # Held-out points are already absent from `full`, so they cannot leak
        # back in through the line groups here.
        for L, W, u, v in full:
            if W in (0.0, FIELD_W):
                groups.setdefault(("W", W), ([0.0, 1.0, -W], []))[1].append((u, v))
            if L in (0.0, 18.625, 37.25):
                groups.setdefault(("L", L), ([1.0, 0.0, -L], []))[1].append((u, v))

        A: List[List[float]] = []
        if full:
            und = self.undistort([(u, v) for _, _, u, v in full], CAMS[cam])
            for (L, W, _, _), (u, v) in zip(full, und):
                A += self._point_rows(L, W, u, v)

        n_lines = 0
        for _key, (world_line, uvs) in groups.items():
            if len(uvs) < 2:
                continue
            A += self._line_rows(world_line, self._fit_line(self.undistort(uvs, CAMS[cam])))
            n_lines += 1

        _, _, vt = np.linalg.svd(np.array(A))
        H = TI_IMG @ vt[-1].reshape(3, 3) @ T_WORLD
        H /= H[2, 2]
        Hi = np.linalg.inv(H)
        Hi /= Hi[2, 2]
        return Hi, len(full), n_lines

    def holdout_errors(self, cam: str, holdout: FrozenSet[Point]) -> Tuple[np.ndarray, int, int]:
        Hi, n_full, n_lines = self.solve(cam, holdout)
        errs: List[float] = []
        for c in self.clicks:
            if c["cam"] != cam or c["L"] is None or c["W"] is None:
                continue
            lw = (float(c["L"]), float(c["W"]))
            if lw not in holdout:
                continue
            und = self.undistort([(c["u"], c["v"])], CAMS[cam])[0]
            p = Hi @ np.array([und[0], und[1], 1.0])
            x, y = p[:2] / p[2]
            errs.append(float(np.hypot(x - lw[0], y - lw[1])))
        return np.asarray(errs, dtype=float), n_full, n_lines


def _stats(errs: np.ndarray) -> str:
    return (
        f"n={len(errs)} mean={errs.mean():.3f} median={float(np.median(errs)):.3f} "
        f"p90={float(np.percentile(errs, 90)):.3f} max={errs.max():.3f} "
        f"rmse={float(np.sqrt((errs**2).mean())):.3f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clicks", type=Path, default=DEFAULT_CLICKS)
    ap.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS)
    ap.add_argument("--policy-mean-m", type=float, default=1.0, help="acceptance mean error (policy default 1.0)")
    ap.add_argument("--min-observations", type=int, default=4, help="contract minimum per camera")
    ap.add_argument("--verify", action="store_true", help="check the solver reproduces the published homography")
    args = ap.parse_args(argv)

    solver = Solver(json.loads(args.clicks.read_text()), json.loads(args.intrinsics.read_text()))

    if args.verify:
        published = np.asarray(json.loads(PUBLISHED_CAM0.read_text())["homography_image_to_field"], float)
        published = published / published[2, 2]
        mine, _, _ = solver.solve("cam0", frozenset())
        delta = float(np.abs(published - mine).max())
        print(f"solver faithfulness: max|delta| vs published cam0 homography = {delta:.3e}")
        if delta > 1e-6:
            print("FAIL: solver does not reproduce the published calibration; results would be meaningless.")
            return 1
        print("OK: solver reproduces the published calibration.\n")

    exit_code = 0
    for cam in ("cam0", "cam1"):
        pts = solver.full_points(cam)
        print("=" * 78)
        print(f"{cam} ({CAMS[cam]}) - {len(pts)} distinct full 2-D points")
        print("=" * 78)

        loo = np.asarray([solver.holdout_errors(cam, frozenset({p}))[0][0] for p in pts])
        print(f"  leave-one-out (generalization estimate): {_stats(loo)}")
        for p, e in zip(pts, loo):
            print(f"     {str(p):<24} {e:7.3f} m")

        print("\n  simultaneous holdout, best achievable mean over all k-subsets:")
        for k in range(1, len(pts)):
            best = None
            for combo in itertools.combinations(pts, k):
                errs, n_full, n_lines = solver.holdout_errors(cam, frozenset(combo))
                if not np.all(np.isfinite(errs)):
                    continue
                if best is None or errs.mean() < best[0].mean():
                    best = (errs, n_full, n_lines, combo)
            if best is None:
                continue
            errs, n_full, n_lines, combo = best
            meets = k >= args.min_observations
            verdict = "PASS" if (errs.mean() <= args.policy_mean_m and meets) else "FAIL"
            note = "" if meets else f" (below contract minimum n>={args.min_observations})"
            print(
                f"     k={k}: best mean={errs.mean():6.3f} m  max={errs.max():7.3f} m"
                f"  [fit on {n_full} pts + {n_lines} lines]  {verdict}{note}"
            )
            if k == args.min_observations and verdict != "PASS":
                exit_code = 2
        print()

    if exit_code:
        print(
            "VERDICT: at least one camera cannot satisfy the held-out contract with the\n"
            "current clicks. This is a data-collection shortfall, not an accuracy problem:\n"
            "holding out the required number of points starves the solve. Collect more full\n"
            "2-D correspondences for the affected camera and re-run."
        )
    else:
        print("VERDICT: both cameras can satisfy the held-out contract with the current clicks.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
