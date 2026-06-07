# Fisheye checkerboard calibration — capture protocol

## Why we're doing this
The dense cone grid proved the near touchline (W≥20, bottom of the frame) is
**residually distorted** — the current fisheye intrinsics (`camera_intrinsics`
NPZ, unknown provenance) don't flatten the bottom of the image, so no homography
maps it correctly. A checkerboard calibration fixes this because:
- corners are **auto-detected** (no manual clicking → no label errors, the thing
  that wrecked the cone solve), and
- you capture **many views** (multi-view → well-conditioned distortion estimate,
  unlike the single-frame cone solve that blew up).

The output is fresh `K` + distortion per camera. We then re-test by undistorting
the cone grid: the bent lower rows (W=20: ~300 px bend) should go straight.

## The target
- A **checkerboard** printed on a **rigid, flat, matte** board (foam-board or
  ply; matte so no glare). Print as **large as practical** — these cameras are
  mounted high/far, so bigger = detectable.
- Recommended: **8×6 or 9×6 inner corners**, squares **≥ 80 mm** (bigger if you
  can). Whatever you use, **measure the square size in mm precisely** — I need it.
- Flat is critical: a warped board ruins the calibration.

## Capture — the one rule that matters
**The board must appear in EVERY region of the frame, and ESPECIALLY the bottom
corners and near touchline** (that's the distorted region we're fixing). A
calibration only corrects distortion where it saw the target.

Per camera (cam0 = left, cam1 = right), record a **video at the exact runtime
resolution (1920×1080)** while a helper slowly moves the board:
1. **Bottom of frame / near field first (priority):** walk the board across the
   near touchline and the two bottom corners, pausing at many spots. Tilt it
   ±30° in different directions at each spot. This region is close to the camera
   so the board is large and easy to detect — get dense coverage here.
2. **Mid field:** sweep left→right at a few depths, tilting.
3. **Far field / top corners:** as far as the board still reads clearly.
4. Hold the board at **varied tilts and rotations** throughout — not flat-on.
   Distortion estimation needs angle variety, not just position.

Aim for **~40–60 frames with a clean full-board detection**, well spread across
the frame. Move **slowly** (no motion blur); good even lighting; whole board
visible and not edge-clipped in each kept frame.

## What to avoid
- Board partly out of frame, blurred, glared, or bent.
- Only flat/centre views (no distortion signal at the edges).
- Different resolution than runtime, or cropping/zooming after capture.
- Missing the bottom corners — that's the whole point.

## What to send me
- `cam0_checkerboard.mp4` and `cam1_checkerboard.mp4` (or a folder of frames).
- The checkerboard **inner-corner count** (e.g. 9×6) and **square size in mm**.

## What I do with it
`scripts/process_checkerboard_calibration.py` will:
1. Sample frames, detect + sub-pixel-refine corners, keep well-spread good ones.
2. Run `cv2.fisheye.calibrate` per camera → fresh `K`, `D`.
3. Write `camera_intrinsics_checkerboard.json` (candidate, not promoted).
4. **Validate**: undistort your cone grid with the new model and re-run the
   row-straightness test — W=20 bend should collapse from ~300 px toward single
   digits. If it does, we rebuild the calibration with full lower-band support.

## Fallback if a field-scale board is impractical
The distortion we care about is at the **bottom of the frame = near field =
close to the camera**, where even a modest board is large in-frame. If you can't
cover the far field, **just cover the near/bottom region densely** — that's where
the fix is needed; the far field already calibrates acceptably.
