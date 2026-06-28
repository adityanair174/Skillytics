---
type: journal
title: Higher-Res Capture Validated — Motion Filter Dead-End, 4608 Recording, New-Ground Calibration
slug: brain/journal/2026-06-27-ball-highres-capture-validation
tags:
- skillytics
- brain
- journal
- ball-tracking
- resolution
- capture
- calibration
updated: 2026-06-27
decision_ref: DEC-2026-06-26-BALL-RES-TILING
summary: Motion filtering (track + per-detection mean/peak) failed to break the 6px ball wall. User then re-recorded at full IMX708 sensor (4608x2592); a faithful crop-level A/B shows higher-res rescues exactly the hard cluttered far balls that 1080p drops below the 0.32 accept threshold (detect/miss flip). Reverses the "resolution-limited dead end" into a validated capture-side fix. New-ground calibration started (cones, click tool).
---

# 2026-06-27 — Higher-res capture validated (and the motion-filter dead-end before it)

## Why this entry exists

Continues the ball-resolution thread from [[2026-06-26-ball-resolution-tiling-audit]] and
[[2026-06-27-ball-phase2efg-training-and-tiling-math]]. Two days of work that were only in the
Claude memory snapshot, not the brain: (1) motion filtering failed as a way to break the 6px
wall; (2) higher-resolution capture was then **validated** on real footage and reverses the
"resolution-limited dead end"; (3) a recording pipeline and a new-ground calibration were started.

## 1. Motion filtering is a dead-end (does NOT break the 6px wall)

After phase2g (diverse, leakage-free) lifted MEAN recall 0.641 -> 0.754 but FP ballooned to 0.407,
the hope was to strip FP with motion (ball moves ballistically; static false objects do not).

- FP breakdown on phase2g: 103/176 FP frames are **out_of_frame** (ball truly gone), 133/176 are
  **detection-source** = genuine over-detection, not occlusion-prediction.
- Pixel-motion feasibility looked strong: at the TRUE ball location the ball out-moves the static
  background ~7000x (fixed camera => static background).
- But every motion GATE failed to separate on the benchmark:
  - track-level filter (drop static/short tracks),
  - per-detection **mean**-motion gate (diluted: a 6px ball averaged over a 20px ROI ~ 0),
  - per-detection **peak**-motion gate.
  All three drop recall and FP *together*; at fp ~ baseline 0.086 the gated recall collapses to
  ~0.35-0.38 (vs baseline 0.64). Reason: many FPs sit on genuinely moving non-ball things (player
  socks, shadows on out_of_frame frames), and real far/slow/blurred balls sometimes barely move.
- **Conclusion:** thresholds, three leakage-free retrains, tiling, and motion filtering all ride
  the same 6px precision/recall curve. Software is exhausted at 1080p; the lever is *capture*.

## 2. Higher-res capture VALIDATED — the real lever

User re-recorded at the full IMX708 sensor **4608x2592** (vs the old 1080p). Architecture note:
processing happens in the **cloud**, so the Pi 5 compute is not the constraint — only recording is.

### Recording pipeline (`~/Desktop/dual_record_highres.py`, runs on the Pi; LOCAL, not in repo)
- Full sensor 4608x2592, AE/AWB settle-then-lock (preserved), **shutter cap** (MAX_SHUTTER_US=4000
  daylight) with gain compensation to freeze the fast ball, high bitrate to preserve the small ball.
- Pi 5 has **no hardware H.264 encoder** -> 2x full-res *software*-encodes at **~10 fps with ~6-8%
  dropped frames**. Acceptable for benchmarking; for production lower bitrate / use NVMe.
- Guards added after first tests: underexposure warning (gain hits ceiling), flicker guidance
  (indoor/floodlit needs a 10ms-multiple shutter on 50Hz; daylight 4000us is fine), and
  **measured-fps tagging** (Pi may not hit the target; tag the MP4 at the real rate).
- Indoor test artifacts (dark image + faint horizontal banding) were diagnosed as **dim-light +
  fast-shutter** (gain maxed, 1/250s slicing 50Hz AC light). A daylight re-record was clean
  (brightness steady ~120, sharp, no banding) — confirming the artifacts are indoor-only.

### Measured on real game footage (`Footy-videos-Adi/Hi-Res/cam0_2026-06-27`, turf pitch, yellow ball)
- Ball is **2.4x bigger** at full-res, everywhere: mid-field 34px vs 14px@1080p; far end 14px vs
  ~6px@1080p; cluttered far edge 22px vs ~9px@1080p.
- Detector **generalizes** to the new pitch and a new (yellow/pink) ball it never trained on — no
  domain gap (frozen + phase2g both fire with high confidence).

### Faithful crop-level A/B (real context; 1080p+std-2x3 vs full-res+finer-4x8; accept threshold 0.32)
| ball | 1080p (~6-9px @det) | full-res (~11-17px @det) | meaning |
| --- | --- | --- | --- |
| 6:29 clean isolated far ball | 0.54 / 0.69 detected | 0.77 / 0.76 detected | both detect; full-res adds margin |
| 7:14 cluttered far ball (turf/dirt edge) | **0.29 / 0.20 -> MISS (<0.32)** | **0.78 / 0.80 -> DETECT** | **detect/miss flip** |

(scores are phase2g / frozen.) The clean ball survives at 1080p; the **cluttered ball — the
benchmark's actual failure mode — is dropped at 1080p and recovered at full-res.** At 1080p the
frozen detector also produced 3 noisy detections (clutter confusion) vs 1 clean detection at
full-res, suggesting higher-res may also cut clutter-driven FP.

### Honest scope
2 balls, crop-level — not the full pipeline with GT across a game. Strong, consistent, and
mechanistically sensible, but the **recall/FP number requires a labeled full-res benchmark**.

## 3. New-ground calibration (started, awaiting user clicks)

To validate end-to-end on the minimap, the new turf pitch (same **37.25m x 27.75m**) needs its own
image->field calibration (new pose, new resolution; existing calibrations are 1080p on a different
ground). User placed cones at the 4 corners + midfield + centre.
- Frames at 3:11 saved: `~/Desktop/calib_cam0_3-11.png`, `calib_cam1_3-11.png` (full-res).
- Click tool: `~/Desktop/click_calib.py` (cv2; 7-point order P1..P7; emphasises same physical P1 +
  same go-around direction for both cameras to avoid a mirrored field frame).
- Open risk: the corner cones sit in the heavy fisheye curl, historically the hardest region to
  undistort (see C10/C14 corner failures in the calibration history). Real cone correspondences out
  there should make it tractable; will report per-point fit error before trusting the minimap.

## Implications / next

- **Adopt full-res capture.** The path to ~85% ball recall is real and lives on the capture side,
  not in more detector retraining or motion tricks. This UPDATES the "resolution-limited" framing of
  [[DEC-2026-06-26-ball-resolution-tiling-audit]]: the limit is real *at 1080p*, and higher-res
  capture is the validated fix.
- **Quantify it:** record hard far/cluttered balls at 4608, label ball visibility, run the full
  pipeline (recall + FP) vs 1080p through the 0.32 gate.
- **Minimap milestone:** calibrate (clicks) -> cloud GPU run of the full pipeline on a short segment
  -> project both cameras to field coords -> minimap accuracy check.
- For production capture: lower bitrate (~20M) and/or record to NVMe to recover fps and kill drops.
