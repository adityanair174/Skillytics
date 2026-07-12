# Ball accuracy validation capture

Purpose: measure absolute ball-position error independently of detector
coverage, visual smoothness, and the points used to solve calibration.

## Capture contract

- Lock both cameras to the final match mount, focus, resolution and fisheye mode.
- Record both cameras at the same frame rate with a fast enough shutter to avoid
  ball-center ambiguity from motion blur.
- Start and finish with a shared LED flash visible to both cameras. Hardware
  timestamps are preferred; the flash is the independent frame-offset check.
- Do not move either camera between calibration, validation and match capture.

## Ground-position validation

1. Survey 24-30 field coordinates with a tape/laser.
2. Keep calibration points and validation positions disjoint.
3. Cover the center, both camera-overlap zones, near/far depth, all touchlines
   and the four corners.
4. Place the match ball at every coordinate for at least one second.
5. Record the ball-contact coordinate, not an approximate visual location.
6. Add controlled rolling sequences along a touchline, midfield line and two
   diagonals.

Required metrics:

- detector center error in raw pixels;
- grounded field error in meters, reported as median and p90;
- stationary-position jitter RMS;
- left/right disagreement on the same surveyed ball;
- error split by camera, depth band, boundary/interior and projection support.

Pilot promotion gates:

- median grounded field error `<= 0.50 m`;
- p90 grounded field error `<= 1.00 m`;
- false-exact rate `< 1%`;
- no clamped, unsupported or predicted observation published as exact;
- trusted visible-ground coverage `>= 85%`.

## Airborne / stereo validation

Only run this after a real synchronized fisheye stereo calibration passes.

1. Place or suspend the ball at surveyed XY positions and known heights such as
   `0.5 m`, `1.0 m` and `2.0 m`.
2. Cover the shared field of view and several ray-intersection angles.
3. Validate epipolar correspondence before triangulation.
4. Reject negative depth, poor cheirality, weak ray angle or high reprojection
   error rather than falling back to an exact-looking ground coordinate.

Stereo gates:

- physical camera-pose reprojection p90 `<= 3 px`;
- epipolar residual p90 `<= 2 px`;
- independently verified synchronization within `0.5 frame`;
- triangulated reprojection error `<= 3 px` in both cameras;
- metric XY/Z gates set from the known-height validation results.

## Evaluation rule

Raw measurements, canonical physical estimates and display-smoothed positions
must remain separate artifacts. Score accuracy before smoothing. A candidate
must improve GT p90 by at least 10% without losing more than 5% trusted recall.
