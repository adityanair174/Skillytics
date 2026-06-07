# Dense-grid calibration diagnosis (2026-06-07)

You clicked a dense 5 m cone grid (46 left / 47 right). A single homography solved
from it failed badly (RMSE 10-12 m). Root cause found — and it is NOT anchor count.

## Decisive test: are the undistorted grid rows straight?

A flat regular grid, *perfectly* fisheye-undistorted, must map to straight rows
(projective geometry preserves straight lines). Measured max "bend" of each row
in undistorted pixel space:

| Row (W) | Left bend | Right bend |
|---|---|---|
| W=0 (far)   | 1.8 px | 1.4 px |
| W=5         | 5.8 px | 3.3 px |
| W=10        | 5.2 px | 68 px |
| W=15        | 91 px  | 136 px |
| W=20 (near) | 350 px | 275 px |

The rows bend **more and more toward the near touchline**. The upper field
(W=0-10) undistorts to straight lines (good); the lower band does not.

## What this means

The fisheye **undistortion itself is inaccurate in the lower/peripheral image
region** (the camera_intrinsics NPZ doesn't fully flatten the bottom of the frame).
A flat-field homography cannot map a curved input — so:

**The lower-band weakness is the LENS MODEL (intrinsics), not the number of anchor
points. Clicking more cones cannot fix it.** This is why every attempt to add
lower-band anchors has plateaued.

(Also found: a few far-corner clicks per camera are catastrophically wrong —
left W15 L35/L37.25 ≈ 35 m off, right far-left/far-corner similar — because those
distant cones are ambiguous in each camera. Those need cleaning regardless.)

## The good news

The dense grid you clicked is itself a **planar calibration target** (known field
positions). We can use it to **re-estimate the lens distortion** instead of relying
on the unknown NPZ — which directly attacks the root cause.

## Options (best first)

1. **Re-estimate intrinsics from your grid.** Feed the clicked cones (raw px) +
   their known (L, W, 0) field positions to cv2.calibrateCamera / fisheye.calibrate
   to get fresh distortion + a homography that fits the whole field. Uses the work
   you just did. Needs the bad far-corner clicks cleaned first. (Single view is a
   bit ill-conditioned, but 40+ points across the field is a lot of constraint.)
2. **Fresh checkerboard fisheye calibration** with deliberate coverage of the image
   periphery / bottom. The textbook fix; most robust; needs a new capture session.
3. **Per-band homographies** (split field into W-bands, fit each separately) — a
   workaround that absorbs the residual distortion piecewise. Now feasible because
   the grid is dense.

## Not the fix

- More lower-band clicks (the model, not the data, is the limit).
- A single homography on the current undistortion (proven here to be impossible for
  the lower band).
