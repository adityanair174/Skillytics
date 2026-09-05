# SKILLYTICS Research Brief: Practical Upgrades for the Football Analytics Pipeline

Date: 2026-05-15
Scope: Camera calibration, homography/minimap, 2-camera stitching/sync, player tracking, ball tracking, edge-vs-cloud.

---

## 1) Camera calibration for football/soccer fields

### Best practical approach
- Use a field-line-based calibration pipeline (single-view sports calibration) as the default, with periodic re-calibration from keyframes.
- Detect stable pitch geometry primitives (touchlines, penalty box lines, center circle arc where visible) and fit camera intrinsics/extrinsics by optimizing reprojection error to a known field template.
- Use robust estimation (RANSAC + M-estimator) to handle occlusions by players/referees.
- If camera model is fixed (typical for amateur capture rigs), cache intrinsics and only re-estimate pose per session.
- Add quality gates: reject calibration frames with poor line coverage, motion blur, or extreme zoom changes.

### Useful references
- OpenCV camera calibration docs (intrinsics, distortion, reprojection error): https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
- OpenCV Hough/line detection (for line primitives): https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html
- FIFA Law 1 field dimensions (template constraints): https://www.theifab.com/laws/latest/the-field-of-play/
- SoccerNet calibration benchmark/task context: https://www.soccer-net.org/tasks/camera-calibration
- Sports field registration repo (practical implementations and baselines): https://github.com/ericsujw/KpSFR

### What to avoid
- Avoid fully manual point-click calibration in production workflows (too fragile, too slow).
- Avoid calibrating every frame if camera is static; it wastes compute and introduces jitter.
- Avoid relying only on corner features (grass textures are weak and repetitive).

### How this applies to Skillytics
- For fixed amateur setups, a “calibrate once + validate periodically” strategy reduces runtime cost while keeping minimap accuracy stable.
- Calibration confidence can be exposed as a pipeline metric to gate downstream analytics (distance covered, heatmaps).

### Suggested experiments for the programmer agent
1. Build a calibration scorecard: line coverage %, reprojection error, minimap drift over 10-minute clips.
2. Compare two modes:
   - Mode A: per-frame pose estimation
   - Mode B: keyframe pose + temporal smoothing
3. Measure downstream impact on tracking-derived distance error and event localization.

---

## 2) Homography and minimap projection

### Best practical approach
- Estimate homography from field markings to canonical 2D pitch coordinates.
- Use at least 4 non-collinear correspondences, but in practice use many line/arc samples and solve with robust fitting.
- Apply temporal smoothing to homography parameters (Kalman/EMA) to reduce jitter in minimap tracks.
- Use per-frame uncertainty to suppress noisy updates; hold last good homography when confidence drops.

### Useful references
- OpenCV homography tutorial (`findHomography`, RANSAC): https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html
- OpenCV perspective transform (`warpPerspective`): https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html
- StatsBomb open football event/data context (for coordinate conventions): https://github.com/statsbomb/open-data
- Soccer analytics ecosystem references (coordinate normalization practices): https://mplsoccer.readthedocs.io/

### What to avoid
- Avoid updating homography from sparse/ambiguous points (e.g., only one sideline visible).
- Avoid projecting detections without confidence checks; one bad H matrix can corrupt possessions/heatmaps.
- Avoid mixing coordinate systems across modules (left-right flip, origin mismatch).

### How this applies to Skillytics
- Reliable homography is the backbone for minimap, team shape metrics, spacing, and distance-based analytics.
- Confidence-aware projection prevents bad frames from polluting aggregate metrics.

### Suggested experiments for the programmer agent
1. Add homography confidence score from inlier ratio + reprojection error.
2. Test three smoothing strategies: none vs EMA vs Kalman.
3. Quantify minimap jitter (px variance in canonical plane) and effect on speed/distance metrics.

---

## 3) Two-camera stitching and synchronization

### Best practical approach
- Synchronize streams using visual event alignment (ball kick peaks, whistle audio if available, or cross-correlation of motion energy).
- Keep stitching lightweight: prefer coordinate-space fusion (fuse tracks in world/minimap space) over full panoramic image stitching for analytics.
- If overlap exists, estimate inter-camera transform via shared field landmarks; if little overlap, align both cameras to the same field template and fuse there.
- Resolve duplicate tracks in overlap using spatial proximity + appearance embedding + temporal consistency.

### Useful references
- OpenCV video alignment primitives (optical flow/ECC registration): https://docs.opencv.org/4.x/dc/d6b/group__video__track.html
- OpenCV motion model alignment (`findTransformECC`): https://docs.opencv.org/4.x/dc/d6b/group__video__track.html#ga473e4b886d0bcc6b65831eb88ed93323
- Norfair (lightweight multi-object tracking and camera motion compensation patterns): https://github.com/tryolabs/norfair
- ByteTrack paper/repo (robust association-by-detection baseline): https://github.com/ifzhang/ByteTrack

### What to avoid
- Avoid pixel-level panorama stitching as the primary path unless the product needs broadcast-style visualization.
- Avoid naive timestamp sync from consumer cameras without correction; clock drift is common.
- Avoid separate per-camera analytics outputs with no identity reconciliation.

### How this applies to Skillytics
- World-space track fusion gives most of the analytics value (coverage, shape, transitions) at much lower compute than full-frame stitching.
- Better sync directly improves pass chains and player-ball interaction timing.

### Suggested experiments for the programmer agent
1. Implement ±2s lag search with motion-energy cross-correlation to auto-sync clips.
2. Compare:
   - A) full-frame stitching prototype
   - B) world-space track fusion
   on compute cost, robustness, and analytics quality.
3. Build duplicate suppression in overlap and evaluate ID consistency over 5–10 minute runs.

---

## 4) Player tracking in small-sided football

### Best practical approach
- Use detector + tracker pipeline tuned for crowded scenes and frequent occlusions.
- Strong practical baseline: YOLO-family detector + ByteTrack/BoT-SORT-style association.
- Fine-tune on small-sided footage with camera-specific augmentations (motion blur, compression noise, variable lighting, bib colors).
- Add team assignment module (color clustering in jersey regions) and optional ReID embedding for re-entry after occlusion.
- Track in image space but evaluate in minimap/world space when calibration is available.

### Useful references
- ByteTrack ECCV 2022 paper: https://arxiv.org/abs/2110.06864
- BoT-SORT repo: https://github.com/NirAharon/BoT-SORT
- Ultralytics tracking docs (detector+tracker integration): https://docs.ultralytics.com/modes/track/
- MOTChallenge evaluation concepts (IDF1, HOTA, MOTA): https://motchallenge.net/

### What to avoid
- Avoid evaluating only mAP; tracking quality needs ID metrics (IDF1/HOTA).
- Avoid overfitting to one pitch/time-of-day.
- Avoid aggressive NMS/conf thresholds that drop partially occluded players.

### How this applies to Skillytics
- Stable IDs are essential for per-player stats, pressing actions, and movement profiling.
- Small-sided games have dense interactions, so ID-switch reduction is more valuable than marginal detector mAP gains.

### Suggested experiments for the programmer agent
1. Baseline matrix:
   - Detector: YOLO variant A/B
   - Tracker: ByteTrack vs BoT-SORT
2. Report mAP + IDF1 + HOTA + runtime (fps) on Skillytics clips.
3. Add jersey-color team classifier and measure effect on analytics correctness (e.g., pass attribution).

---

## 5) Ball tracking for small fast objects

### Best practical approach
- Use a dedicated ball detector model (small-object optimized) separate from player detector.
- Use multi-scale training/inference, higher input resolution for detector head, and temporal linking (tracklet building with motion priors).
- Fuse cues: detection confidence + motion continuity + proximity to player-foot interactions.
- Handle missed detections via short-horizon interpolation and physics-constrained filtering.

### Useful references
- SoccerNet tracking/spotting tasks (ball/event context): https://www.soccer-net.org/tasks
- OpenCV Kalman filter API (temporal smoothing/interpolation): https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html
- SAHI (sliced inference for small objects, useful in high-res frames): https://github.com/obss/sahi
- YOLO small-object issue discussions and practical tips (anchor/stride/resolution tuning): https://docs.ultralytics.com/

### What to avoid
- Avoid relying on a generic person+ball model without task-specific tuning.
- Avoid excessive temporal smoothing that lags rapid ball direction changes.
- Avoid evaluating only per-frame precision; ball possession/event extraction needs temporal continuity metrics.

### How this applies to Skillytics
- Better ball trajectories unlock more reliable pass maps, possession chains, and shot/pass event detection.
- Ball quality often bottlenecks tactical insights even when player tracking is strong.

### Suggested experiments for the programmer agent
1. Train/evaluate dedicated ball head vs joint detector.
2. Test SAHI vs native high-res inference for recall on distant balls.
3. Measure trajectory continuity, possession-segment accuracy, and pass-event F1.

---

## 6) Edge vs cloud processing tradeoffs

### Best practical approach
- Split pipeline by latency and compute intensity:
  - Edge: lightweight detection/tracking preview, QC checks, clip chunking.
  - Cloud: heavy reprocessing, model ensembles, batch analytics, long-horizon stitching.
- Use adaptive processing tiers:
  - Tier 1 (fast): near-real-time low-cost model.
  - Tier 2 (quality): asynchronous high-accuracy rerun on selected segments.
- Compress and upload metadata-first (tracks/events) before full video when bandwidth is constrained.

### Useful references
- NVIDIA DeepStream (edge video analytics patterns): https://developer.nvidia.com/deepstream-sdk
- AWS video analytics architecture examples: https://aws.amazon.com/solutions/implementations/video-analytics/
- Google Cloud media/video AI architecture guides: https://cloud.google.com/architecture/media-entertainment
- Roboflow deployment patterns (edge/cloud inference practical notes): https://roboflow.com/deploy

### What to avoid
- Avoid all-cloud default for every amateur match if upload bandwidth and cost are constrained.
- Avoid all-edge default if model updates and quality control become unmanageable.
- Avoid ignoring total cost of ownership (GPU hours + storage + egress + ops overhead).

### How this applies to Skillytics
- A hybrid model likely gives best product economics: quick feedback to users + higher-quality final analytics later.
- Tiered inference allows Skillytics to control COGS while preserving premium-quality outputs where it matters.

### Suggested experiments for the programmer agent
1. Build a cost/latency benchmark table across three deployments:
   - Edge-only
   - Cloud-only
   - Hybrid tiered
2. Track KPIs: end-to-end latency, $/match, GPU-minutes/match, final analytics accuracy.
3. Add policy: reprocess only low-confidence segments in cloud and measure savings.

---

## Cross-cutting recommendation: evaluation harness

### Best practical approach
- Create a fixed internal benchmark set (diverse pitches, lighting, camera positions, match formats).
- Standardize metrics by module:
  - Calibration: reprojection error, field alignment error
  - Homography: minimap jitter/drift
  - Tracking: IDF1/HOTA/MOTA/FPS
  - Ball: recall@small-size bins, trajectory continuity, event F1
  - System: latency and cost per match

### Useful references
- FiftyOne (dataset curation/eval visualization): https://github.com/voxel51/fiftyone
- Weights & Biases experiment tracking: https://wandb.ai/site
- MOT metrics reference: https://motchallenge.net/results/MOT17/

### What to avoid
- Avoid changing models without locked validation slices.
- Avoid one-metric optimization that hurts downstream analytics utility.

### How this applies to Skillytics
- A stable harness prevents regressions and helps choose improvements that matter to user-visible insights, not just lab metrics.

### Suggested experiments for the programmer agent
1. Implement one-command benchmark run for all major modules.
2. Add regression gates in CI for key metrics and runtime budgets.
3. Publish weekly trend dashboard for model quality vs compute cost.

---

## Prioritized implementation order (practical)
1. Calibration confidence + homography smoothing (high impact, low-medium effort)
2. Player tracking benchmark (detector/tracker matrix + ID metrics)
3. Ball-specific model improvements (small-object recall + temporal continuity)
4. Two-camera world-space fusion and sync
5. Hybrid edge/cloud cost optimizer

How this applies to Skillytics
