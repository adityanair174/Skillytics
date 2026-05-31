# Intrinsics & Undistortion Diagnostic

Created: 2026-05-31
Status: diagnostic only — no calibration files modified

---

## Summary (read first)

The lower-band homography failure is **primarily caused by an insufficient lens distortion model**, not by bad cone clicks, coordinate-space mismatch, or a fundamental homography limitation.

**Root cause:** `camera_intrinsics.json` was generated using a single k1 coefficient
(Brown-Conrady standard model) estimated from only 8 upper/mid-field markers. The
cameras are genuine fisheye lenses. The proper fisheye calibration (cv2.fisheye,
4-term equidistant model) already exists in the repo at:

```
multi-cam-tracker/Association/calib/left_fisheye_calib.npz
multi-cam-tracker/Association/calib/right_fisheye_calib.npz
```

Because k1-only does not correctly compensate fisheye distortion at the image
edges, the "undistorted" points — especially in the lower band (v ≈ 700–1080 px)
— are wrong. RANSAC correctly rejects those points as geometrically inconsistent
with the rest of the solve.

---

## Q1. How was camera_intrinsics.json generated?

Script: `scripts/produce_undistorted_calibration.py`

Procedure:
1. Loaded the 8-point merged calibration candidate (`markings_merged_v2v3_candidate.yaml`).
2. Called `cv2.calibrateCamera` with flags:
   - `CALIB_FIX_ASPECT_RATIO` — assumes fx = fy
   - `CALIB_FIX_PRINCIPAL_POINT` — forces cx = 959.5, cy = 539.5 (image center)
   - `CALIB_FIX_K2 | CALIB_FIX_K3 | CALIB_ZERO_TANGENT_DIST` — zeroes all distortion terms except k1
3. Undistorted the 8 image points with the resulting k1.
4. Solved the homography on undistorted points.
5. Saved K and dist to `camera_intrinsics.json`.

**Critical constraint violations:**
- `cv2.calibrateCamera` with 8 points and only 1 free distortion parameter is
  severely underconstrained. The estimated k1 is fit to the specific 8 calibration
  points, not to the lens as a whole.
- All 8 input points are in the upper/mid field (y = 0–20 m), corresponding to
  v ≈ 200–740 px (top half of image). The lower band (v ≈ 700–1100 px) was never
  constrained during k1 estimation.

---

## Q2. Is it standard pinhole or fisheye calibration?

**Current `camera_intrinsics.json`:** Standard Brown-Conrady (`cv2.calibrateCamera`),
k1-only. The `dist` array is `[k1, 0, 0, 0, 0]`.

**The cameras are genuine fisheye.** The existing fisheye calibration files use
`cv2.fisheye` with a 4-term equidistant model (k1, k2, k3, k4):

| | Left camera | Right camera |
|---|---|---|
| Fisheye D (k1..k4) | [0.093, 0.032, −0.242, 0.199] | [0.151, −0.292, 0.303, −0.121] |
| Current dist (k1 only) | [−0.148, 0, 0, 0, 0] | [−0.146, 0, 0, 0, 0] |

Note the sign flip on k1: the fisheye D coefficients are positive (barrel), while
the Brown-Conrady k1 is negative. These are **different models** — they cannot be
compared directly.

---

## Q3. What image resolution does it assume?

Both `camera_intrinsics.json` cameras: **1920×1080**.
Both `cam0_marking_frame.png` / `cam1_marking_frame.png`: **1920×1080**.

**Resolution match: YES.** This is not a source of error.

---

## Q4. Does that resolution match the current 1920×1080 frames?

Yes. The intrinsics were fitted at 1920×1080 and the pipeline runs at 1920×1080.
No scaling mismatch.

---

## Q5. What undistortion function is used at runtime?

`product_pipeline/src/product_pipeline/metric_projection.py`:

```python
def undistort_point(point_xy, camera_matrix, dist_coeffs):
    pts = np.asarray([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, camera_matrix, dist_coeffs, P=camera_matrix)
    return float(undist[0,0,0]), float(undist[0,0,1])
```

This uses `cv2.undistortPoints` — the standard Brown-Conrady model.

**The fisheye model would use `cv2.fisheye.undistortPoints` with a different call
signature and D coefficients.** The two functions are not interchangeable.

---

## Q6. Are calibration points and lower-band points in the same coordinate space?

**Yes — but the coordinate space itself is wrong.**

Both the calibration YAML image_points and the runtime undistortion use the same
function (`cv2.undistortPoints`) with the same k1-only model. So they are
internally consistent. The problem is that the coordinate space they share is
an inadequately undistorted space, not a truly undistorted space.

There is no coordinate-space mismatch bug. The mismatch is between what the
model claims and what the lens actually does.

---

## Q7. Are lower-band undistorted points going outside the frame or becoming unstable?

| Camera | Cone | Raw (u, v) | Undistorted (u, v) | Shift (px) |
|---|---|---|---|---|
| left | C10 | (577, 688) | (561, 694) | 17 px |
| left | C11 | (340, 970) | (200, 1068) | **171 px** |
| left | C16 | (1332, 714) | (1347, 721) | 17 px |
| right | C12 | (950, 1070) | (949, **1108**) | 38 px (v outside frame) |
| right | C14 | (1487, 649) | (1527, 657) | 40 px |
| right | C16 | (835, 703) | (834, 704) | 2 px |

For comparison, upper/mid solve points:
| Camera | Cone | Raw (u, v) | Shift (px) |
|---|---|---|---|
| left | M_y00_x30 | (1612, 250) | **131 px** |
| left | M_y20_x15 | (904, 709) | 1 px |
| left | M_y20_x25 | (1915, 733) | 0 px |
| right | M_y20_x15 | (344, 740) | **80 px** |

**Observations:**
- Left C11 shifts 171 px — the largest shift in the entire dataset. This point is
  near the bottom-left corner, the most distorted region of a fisheye lens.
- Right C12 moves to v=1108, outside the 1080 frame boundary — the k1 model
  is extrapolating beyond the image extent.
- Critically, the shift magnitudes are highly inconsistent (0–171 px range).
  A well-calibrated lens model would produce smooth, spatially coherent shifts.
  The inconsistency indicates the k1-only model is not capturing the actual
  distortion field.

---

## Q8. Do straight lines look straight after undistortion?

Visual inspection of `intrinsics_diagnostics/left_raw_vs_undistorted.png`:

**No. The fence netting, goal post, and turf stripe lines remain visibly curved
in the "undistorted" frame.** The k1-only correction is almost imperceptible
compared to the raw frame — visually the two frames are nearly identical. This
is diagnostic of an inadequate distortion correction for a fisheye camera.

A correct undistortion would straighten the fence and goal lines noticeably.

---

## Q9. Failure mode diagnosis

| Hypothesis | Evidence | Verdict |
|---|---|---|
| Bad cone clicks | C16 errors well after undistortion (~1.1m), C11 also reasonable (1.1m) when in solve | Unlikely primary cause |
| Wrong coordinate space | Both calibration YAML and runtime use same function/model | No mismatch bug |
| Bad cone labels (wrong world coords) | Field layout YAML explicitly defines C10–C16 coords; approved by visual inspection | Unlikely |
| Intrinsics over-fitted to 8 upper/mid points | k1 estimated from only 8 far-field markers, no lower-band constraint | **YES — contributing** |
| Wrong distortion model (Brown-Conrady vs fisheye) | Visual inspection shows fence/lines still curved after "undistortion"; fisheye NPZs exist but are not used | **YES — primary cause** |
| Single homography limitation | RANSAC rejects lower-band points specifically. But C11 and C16 both enter the inlier set at ~1m error when close to solve region, suggesting the homography model itself is adequate if undistortion were correct | Secondary (exacerbated by bad undistortion) |

**Primary cause: k1-only Brown-Conrady cannot adequately compensate fisheye
distortion. The lower-band region (v > 700 px) is not covered by the calibration
constraint set, so the model has no fidelity there.**

**Secondary cause: k1 estimated from 8 field markers instead of a dedicated
checkerboard calibration. This produces an approximate k1 that happens to work
for the constrained upper/mid region but extrapolates incorrectly.**

---

## Q10. Recommended next experiment

**Use the existing fisheye NPZ calibrations to re-derive the undistorted calibration.**

Files already available:
```
multi-cam-tracker/Association/calib/left_fisheye_calib.npz   (K, D, image_size)
multi-cam-tracker/Association/calib/right_fisheye_calib.npz  (K, D, image_size)
```

These were generated with `cv2.fisheye.calibrate` (proper equidistant model).

**Step-by-step experiment:**

1. Load `left_fisheye_calib.npz` and `right_fisheye_calib.npz` (K, D per camera).
2. For each camera, undistort the 8pt solve points using `cv2.fisheye.undistortPoints`.
3. Solve homography on fisheye-undistorted points → new calibration YAML.
4. Undistort the approved lower-band raw clicks the same way.
5. Run the lower-band projection audit with the new homography.
6. Compare:
   - New lower-band median error vs current 3.13 m
   - Whether RANSAC accepts lower-band points (test by solving 8pt+lower-band with fisheye undistortion)
7. Also generate raw vs fisheye-undistorted frames — fence/goal lines should be
   visibly straighter than the k1-only result.

**If fisheye undistortion fixes lower-band errors:**
→ Replace `camera_intrinsics.json` with the fisheye parameters and update
  `undistort_point` to use `cv2.fisheye.undistortPoints`.

**If fisheye undistortion still gives large lower-band errors:**
→ The fisheye NPZ calibration quality needs to be assessed (unknown checkerboard
  coverage, unknown frame conditions when calibrated).
→ Collect a dedicated checkerboard calibration session with coverage at the
  bottom of the frame.

---

## Artifact paths

| Artifact | Path |
|---|---|
| Visual diagnostic: raw vs undistorted | `calibration/intrinsics_diagnostics/left_raw_vs_undistorted.png` |
| Visual diagnostic: raw vs undistorted | `calibration/intrinsics_diagnostics/right_raw_vs_undistorted.png` |
| Visual diagnostic: point shift overlay | `calibration/intrinsics_diagnostics/left_lower_band_point_shift.png` |
| Visual diagnostic: point shift overlay | `calibration/intrinsics_diagnostics/right_lower_band_point_shift.png` |
| Current intrinsics (k1-only) | `calibration/camera_intrinsics.json` |
| Fisheye calibration (left) | `multi-cam-tracker/Association/calib/left_fisheye_calib.npz` |
| Fisheye calibration (right) | `multi-cam-tracker/Association/calib/right_fisheye_calib.npz` |
| Intrinsics generation script | `scripts/produce_undistorted_calibration.py` |
| Lower-band truth pack | `calibration/lower_band_truth_pack_filled.yaml` |
| Lower-band audit runner | `calibration/run_lower_band_audit.py` |
