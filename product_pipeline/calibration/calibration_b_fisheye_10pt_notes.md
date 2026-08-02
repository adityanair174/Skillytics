# Calibration B opt-in runtime notes

> **Accuracy status:** runtime-launchable, but not held-out validated. The
> manual points and the Game4 A/B windows below are candidate-screening and
> operational evidence. They do not establish predictive metric accuracy and
> do not unlock projection-derived product claims.

Selection
- Launcher profile: `calibration-b`
- Canonical command: `./scripts/run_skillytics.sh --profile calibration-b`

Runtime contract
- Calibration YAML: `product_pipeline/calibration/calibration_b_fisheye_10pt.yaml`
- Intrinsics JSON: `product_pipeline/calibration/camera_intrinsics_fisheye_runtime_b.json`
- Detection transform: one fisheye undistort before homography through the existing `run_game` projection path.

Known benign limitation
- Right-camera near-touchline y≈27.75 overshoot persists in a narrow pocket during some single-track episodes.
- In those cases B can clamp to roughly `[26.5, 27.75]` on the right side.
- This was accepted as non-blocking because pooled and per-camera A/B still favored B on clamp / exact / unsupported across the selected lower-band-heavy windows.

Validation scope & operational caveats
- Single-match validation: all A/B evidence to date is from one match clip (`game4`,
  2700 frames) sliced into multiple time-windows — not multiple matches. A second
  real match would test robustness of play distributions, not re-derive geometry.
- Camera-mount dependency: this calibration is bound to the physical camera
  installation, not to any match. It is valid for every game on that installation
  ONLY while the cameras are not moved or refocused. If the mounting changes, both A
  and B must be recalibrated from fresh marking frames.
- End-to-end runtime wiring was exercised on saved Game4 detections via the real
  runtime resolver (`run_game._resolve_projection_config`); the resulting minimap
  was visually plausible in that operator review. This is not independent
  held-out calibration validation.
  See `output/calibration_b_profile_minimap/` and
  `scripts/render_b_profile_minimap.py`.

Deferred follow-up (do not do in this profile)
- Add right-camera anchor `P04` at field `[27.94, 27.75]` if/when a tighter right-touchline constraint is needed.
- Do not re-click, re-solve, or change fusion logic as part of this opt-in profile.
